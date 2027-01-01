// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Privacy-sanitized live KOTH meta ingestion & Markout radar (`cargo xtask ingest-live`).
//
// Reads `runs/stolen_decks.jsonl` and `runs/matches/*.think.jsonl`, filters to modern eras
// (`v6+`, skipping legacy `v4`/`v5`) and non-forfeit decisive matches (`final_round >= 2 &&
// rpc_count >= 6`), applies an in-memory per-player cap (`min(games_p, 6)`) without ever
// emitting PII (zero room IDs, UIDs, `guest-*`, player handles, or host paths), atomically
// writes gitignored `runs/live_meta_overlay.toml` (LIFO newest-3 lists, trio-normalized mass)
// and `runs/v8_hotlist.toml` (joined with `think.jsonl` bot `pilot_wr`, anchored to empirical
// modern-era baseline `mu_0`), and prints a crisp card-conditional `Delta-V` Markout summary.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::{DeckPool, is_obtainable_action_card, verify_deck_parts};
use retaim_core::generated_share_ids::official_to_share_id;
use retaim_core::share_code::{contains_block_word, decode_share_code, encode_share_code};
use retaim_core::v2::types::tag_bit;
use serde_json::Value;

pub(crate) const COVERAGE_MIN_SHARE: f64 = 0.005;

const PLAYER_TRIO_CAP: f64 = 6.0;
const EB_PRIOR_GAMES: f64 = 8.0;
const MAX_DECKS_PER_TRIO_OVERLAY: usize = 6;
const OVERLAY_TRIO_MIN_W: f64 = 0.5;
const OVERLAY_TRIO_MAX_W: f64 = 25.0;
const OVERLAY_TRIO_EXP: f64 = 0.65;
const HOTLIST_MIN_W: f64 = 0.5;
const HOTLIST_MAX_W: f64 = 4.0;
const HOTLIST_CONF_K: f64 = 4.0;
const HOTLIST_SLOPE: f64 = 12.0;

#[derive(Clone, Debug)]
struct CleanMatch {
    chars: [u32; 3],
    cards: [u32; 30],
    share_code: String,
    trio_key: [u32; 3],
    bot_won: bool,
    final_round: u32,
    /// In-memory-only player deduplication key (NEVER written to any output).
    player_key: String,
    /// In-memory-only room ID for joining `think.jsonl` pilot rows when `game_log_stem` is absent.
    room_id: Option<i64>,
    /// In-memory-only `game_log` basename without `.json` (unique join key across server restarts).
    game_log_stem: Option<String>,
    /// Optional KOTH deck source (`seed`, `stolen`, `forge`, etc.) for `deck_source_wr_gap` fallback.
    deck_source: Option<String>,
}

#[derive(Clone, Debug)]
struct PilotMatch {
    chars: [u32; 3],
    cards: [u32; 30],
    share_code: String,
    trio_key: [u32; 3],
    bot_won: bool,
    /// In-memory-only player key joined from `stolen_decks.jsonl` via `room_id`.
    player_key: String,
}

#[derive(Default, Clone, Debug)]
struct PlayerTally {
    wins: u64,
    games: u64,
}

#[derive(Default, Clone, Debug)]
struct TrioAgg {
    opp_by_player: HashMap<String, PlayerTally>,
    pilot_by_player: HashMap<String, PlayerTally>,
    sum_round: u64,
    raw_opp_games: u64,
    raw_pilot_games: u64,
    /// Up to `MAX_DECKS_PER_TRIO_OVERLAY` unique opponent canonical lists, newest-first (LIFO).
    opp_decks_lifo: Vec<(String, [u32; 3], [u32; 30])>,
    seen_opp_cards: HashSet<[u32; 30]>,
    /// Newest bot canonical decklist (fallback for hotlist when a trio has pilot games only).
    pilot_deck_latest: Option<(String, [u32; 3], [u32; 30])>,
}

#[derive(Default, Clone, Debug)]
struct CardMarkout {
    count: u64,
    sum_dv: f64,
}

#[derive(Default, Clone, Debug)]
struct TagSharpness {
    count: u64,
    sum_q_minus_v: f64,
    sum_v_pub: f64,
}

#[derive(Default, Clone, Debug)]
struct LiveHealthStats {
    so_p3_searches: u64,
    so_p3_zero_sims: u64,
    so_p3_budget_util_sum: f64,
    so_p3_budget_util_n: u64,
    carryover_seen: u64,
    carryover_hits: u64,
    policy_fallback_count: u64,
    mask_drift_total: u64,
    opp_unseen_appended_total: u64,
    deck_source_wl: BTreeMap<String, (u64, u64)>, // (wins, total)
}

#[derive(Default, Debug)]
struct ThinkScanResult {
    pilot_matches: Vec<PilotMatch>,
    dropped_legacy: usize,
    top_shocks: Vec<(u32, u64, f64)>,
    tag_sharpness: BTreeMap<String, TagSharpness>,
    health: LiveHealthStats,
}

#[derive(Default, Debug)]
struct IngestReport {
    total_rows: usize,
    kept_matches: usize,
    kept_pilot_matches: usize,
    dropped_legacy: usize,
    dropped_pilot_legacy: usize,
    dropped_forfeit: usize,
    dropped_short: usize,
    dropped_draw: usize,
    dropped_invalid: usize,
    overlay_decks: usize,
    hotlist_trios: usize,
    mu_0: f64,
    top_shocks: Vec<(u32, u64, f64)>,
    tag_sharpness: BTreeMap<String, TagSharpness>,
    health: LiveHealthStats,
}

fn canonical_trio(mut chars: [u32; 3]) -> [u32; 3] {
    chars.sort_unstable();
    chars
}

/// Returns `true` when explicit metadata marks the record as legacy `v4`/`v5` era.
/// Minimal records with all metadata fields absent return `false` (kept for unit tests).
fn is_legacy_era(
    arch: Option<&str>,
    ckpt: Option<&str>,
    tag: Option<&str>,
    upd: Option<u64>,
) -> bool {
    if let Some(a) = arch {
        let al = a.to_ascii_lowercase();
        if al.starts_with("v4") || al.starts_with("v5") {
            return true;
        }
    }
    if let Some(t) = tag {
        let tl = t.to_ascii_lowercase();
        if tl.starts_with("v4") || tl.starts_with("v5") {
            return true;
        }
    }
    if let Some(c) = ckpt {
        let cl = c.to_ascii_lowercase();
        if cl.contains("m4_v4")
            || cl.contains("_v4_")
            || cl.contains("_v5_")
            || cl.contains("univ_u5725")
            || cl.contains("v4.")
            || cl.contains("v5.")
        {
            return true;
        }
    }
    arch.is_none() && ckpt.is_none() && tag.is_none() && upd == Some(5725)
}

fn extract_player_key(v: &Value) -> String {
    if let Some(s) = v.get("opp_name").and_then(Value::as_str)
        && !s.is_empty()
    {
        return s.to_string();
    }
    if let Some(s) = v.get("uid").and_then(Value::as_str)
        && !s.is_empty()
    {
        return s.to_string();
    }
    "__anon__".to_string()
}

fn capped_eff_stats(by_player: &HashMap<String, PlayerTally>) -> (f64, f64) {
    let mut w_eff = 0.0f64;
    let mut n_eff = 0.0f64;
    for t in by_player.values() {
        if t.games == 0 {
            continue;
        }
        let g = t.games as f64;
        let cap_g = g.min(PLAYER_TRIO_CAP);
        let scale = (PLAYER_TRIO_CAP / g).min(1.0);
        n_eff += cap_g;
        w_eff += (t.wins as f64) * scale;
    }
    (w_eff, n_eff)
}

fn is_clean_stolen_row(v: &Value) -> bool {
    let is_forfeit = v
        .get("is_instant_forfeit")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let reason = v
        .get("decision")
        .or_else(|| v.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if is_forfeit || reason == "swap_forfeit" || reason == "keep_forfeit" {
        return false;
    }
    let final_round = v.get("final_round").and_then(Value::as_u64).unwrap_or(0);
    let rpc_count = v.get("rpc_count").and_then(Value::as_u64).unwrap_or(0);
    final_round >= 2 && rpc_count >= 6
}

fn parse_clean_match(v: &Value) -> Result<CleanMatch, &'static str> {
    let is_forfeit = v
        .get("is_instant_forfeit")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let reason = v
        .get("decision")
        .or_else(|| v.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if is_forfeit || reason == "swap_forfeit" || reason == "keep_forfeit" {
        return Err("forfeit");
    }
    let arch = v.get("arch").and_then(Value::as_str);
    let ckpt = v.get("checkpoint").and_then(Value::as_str);
    let tag = v.get("tag").and_then(Value::as_str);
    let upd = v.get("checkpoint_upd").and_then(Value::as_u64);
    if is_legacy_era(arch, ckpt, tag, upd) {
        return Err("legacy");
    }
    let final_round = v.get("final_round").and_then(Value::as_u64).unwrap_or(0);
    let rpc_count = v.get("rpc_count").and_then(Value::as_u64).unwrap_or(0);
    if final_round < 2 || rpc_count < 6 {
        return Err("short");
    }
    let share_code_raw = v
        .get("opp_share_code")
        .or_else(|| v.get("share_code"))
        .and_then(Value::as_str)
        .ok_or("invalid")?;
    let (chars, cards) = decode_share_code(&REGISTRY_V2, share_code_raw).map_err(|_| "invalid")?;
    // Match upstream live server `verifyDeck` (`packages/server/src/utils.ts:110-126`), which
    // enforces per-card singleton caps rather than global Legend/Blessing caps.
    verify_deck_parts(&REGISTRY_V2, &chars, &cards).map_err(|_| "invalid")?;
    let canonical_code = encode_share_code(&chars, &cards).map_err(|_| "invalid")?;
    if contains_block_word(&canonical_code) {
        return Err("invalid");
    }
    let bot_won = if let Some(b) = v.get("bot_won").and_then(Value::as_bool) {
        b
    } else if let Some(res) = v
        .get("outcome")
        .or_else(|| v.get("result"))
        .and_then(Value::as_str)
    {
        match res {
            "WIN" | "win" | "W" => true,
            "LOSS" | "loss" | "L" => false,
            "DRAW" | "draw" | "D" => return Err("draw"),
            _ => return Err("invalid"),
        }
    } else {
        match reason {
            "swap_loss" | "loss" => false,
            "keep_win" | "win" => true,
            _ => return Err("invalid"),
        }
    };
    let game_log_stem = v
        .get("game_log")
        .and_then(Value::as_str)
        .and_then(|s| Path::new(s).file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.trim_end_matches(".json").to_string())
        .filter(|s| !s.is_empty());
    let deck_source = v
        .get("deck_source")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok(CleanMatch {
        chars,
        cards,
        share_code: canonical_code,
        trio_key: canonical_trio(chars),
        bot_won,
        final_round: final_round as u32,
        player_key: extract_player_key(v),
        room_id: v.get("room_id").and_then(Value::as_i64),
        game_log_stem,
        deck_source,
    })
}

fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
    }
    let tmp_path = path.with_extension(format!("toml.tmp.{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        f.write_all(content.as_bytes())
            .map_err(|e| format!("failed to write {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed to sync {}: {e}", tmp_path.display()))?;
    }
    fs::rename(&tmp_path, path).map_err(|e| {
        format!(
            "failed to rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        )
    })
}

fn build_overlay_and_hotlist(
    matches: &[CleanMatch],
    pilot_matches: &[PilotMatch],
    max_decks_per_trio_overlay: usize,
) -> (String, String, usize, usize, f64) {
    let mut trios: BTreeMap<[u32; 3], TrioAgg> = BTreeMap::new();
    let max_per_trio = max_decks_per_trio_overlay.max(1);

    // Aggregate per-player opponent tallies (all matches) and pick up to `max_per_trio` unique
    // canonical lists in LIFO (newest-first) order.
    for m in matches.iter().rev() {
        let agg = trios.entry(m.trio_key).or_default();
        let pt = agg.opp_by_player.entry(m.player_key.clone()).or_default();
        pt.games += 1;
        if m.bot_won {
            pt.wins += 1;
        }
        agg.raw_opp_games += 1;
        agg.sum_round += u64::from(m.final_round);
        let mut sorted = m.cards;
        sorted.sort_unstable();
        if agg.opp_decks_lifo.len() < max_per_trio && agg.seen_opp_cards.insert(sorted) {
            agg.opp_decks_lifo
                .push((m.share_code.clone(), m.chars, m.cards));
        }
    }

    // Join pilot matches (newest-first if caller provides sorted/chronological order).
    for pm in pilot_matches.iter().rev() {
        let agg = trios.entry(pm.trio_key).or_default();
        let pt = agg
            .pilot_by_player
            .entry(pm.player_key.clone())
            .or_default();
        pt.games += 1;
        if pm.bot_won {
            pt.wins += 1;
        }
        agg.raw_pilot_games += 1;
        if agg.pilot_deck_latest.is_none() {
            agg.pilot_deck_latest = Some((pm.share_code.clone(), pm.chars, pm.cards));
        }
    }

    // Compute empirical modern-era baseline WR `mu_0` from capped opponent stats (fallback 0.60).
    let mut tot_w_eff = 0.0f64;
    let mut tot_n_eff = 0.0f64;
    for agg in trios.values() {
        let (we, ne) = capped_eff_stats(&agg.opp_by_player);
        tot_w_eff += we;
        tot_n_eff += ne;
    }
    let mu_0 = if tot_n_eff > 0.0 {
        (tot_w_eff / tot_n_eff).clamp(0.50, 0.72)
    } else {
        0.60
    };

    // Strict PII allowlist: ONLY official char IDs, canonical share code, and aggregate numeric stats.
    let mut overlay = String::from(
        "# Auto-generated PII-sanitized live-meta overlay (do not commit).\n\
         # Contains strictly canonical share codes and aggregate counts (LIFO, player-capped).\n\n",
    );
    let mut overlay_decks = 0usize;
    for (trio, agg) in &trios {
        if agg.opp_decks_lifo.is_empty() {
            continue;
        }
        let (_, n_opp_eff) = capped_eff_stats(&agg.opp_by_player);
        let w_trio = (1.0 + n_opp_eff)
            .powf(OVERLAY_TRIO_EXP)
            .clamp(OVERLAY_TRIO_MIN_W, OVERLAY_TRIO_MAX_W);
        let per_deck_w = w_trio / (agg.opp_decks_lifo.len() as f64);
        for (idx, (code, chars, _)) in agg.opp_decks_lifo.iter().enumerate() {
            let name = format!("trio_{}_{}_{}_v{}", trio[0], trio[1], trio[2], idx + 1);
            let _ = std::fmt::Write::write_fmt(
                &mut overlay,
                format_args!(
                    "[[deck]]\nname = \"{name}\"\nshare_code = \"{code}\"\nweight = {per_deck_w:.3}\ntags = [\"live_overlay\", \"c_{}_{}_{}\", \"neff_{:.1}\"]\n\n",
                    chars[0], chars[1], chars[2], n_opp_eff
                ),
            );
            overlay_decks += 1;
        }
    }

    // Hotlist ranks trios descending by deficit-weighted score combining capped opponent-faced WR
    // and capped bot-piloted WR, anchored to empirical modern-era baseline `mu_0`.
    struct HotRow {
        trio: [u32; 3],
        code: String,
        weight: f64,
        deficit: f64,
        n_eff_max: f64,
        eb_opp: f64,
        eb_pil: f64,
    }
    let mut ranked: Vec<HotRow> = Vec::new();
    for (&trio, agg) in &trios {
        let code = if let Some((c, _, _)) = agg.opp_decks_lifo.first() {
            c.clone()
        } else if let Some((c, _, _)) = agg.pilot_deck_latest.as_ref() {
            c.clone()
        } else {
            continue;
        };
        let (w_opp_eff, n_opp_eff) = capped_eff_stats(&agg.opp_by_player);
        let (w_pil_eff, n_pil_eff) = capped_eff_stats(&agg.pilot_by_player);
        let eb_opp = if n_opp_eff > 0.0 {
            (w_opp_eff + EB_PRIOR_GAMES * mu_0) / (n_opp_eff + EB_PRIOR_GAMES)
        } else {
            mu_0
        };
        let eb_pil = if n_pil_eff > 0.0 {
            (w_pil_eff + EB_PRIOR_GAMES * mu_0) / (n_pil_eff + EB_PRIOR_GAMES)
        } else {
            mu_0
        };
        let def_opp = (mu_0 - eb_opp).max(0.0);
        let def_pil = (mu_0 - eb_pil).max(0.0);
        let conf_opp = n_opp_eff / (n_opp_eff + HOTLIST_CONF_K);
        let conf_pil = n_pil_eff / (n_pil_eff + HOTLIST_CONF_K);
        let score = (def_opp * conf_opp).max(def_pil * conf_pil);
        let deficit = def_opp.max(def_pil);
        let n_eff_max = n_opp_eff.max(n_pil_eff);
        let weight = (HOTLIST_MIN_W + HOTLIST_SLOPE * score).clamp(HOTLIST_MIN_W, HOTLIST_MAX_W);
        ranked.push(HotRow {
            trio,
            code,
            weight,
            deficit,
            n_eff_max,
            eb_opp,
            eb_pil,
        });
    }
    ranked.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| b.deficit.total_cmp(&a.deficit))
            .then_with(|| b.n_eff_max.total_cmp(&a.n_eff_max))
            .then_with(|| a.trio.cmp(&b.trio))
    });

    let mut hotlist = String::from(
        "# Auto-generated PII-sanitized v8 hotlist (do not commit).\n\
         # Ranked descending by player-capped EB deficit vs modern-era baseline (opp & pilot WR).\n\n",
    );
    let _ = std::fmt::Write::write_fmt(
        &mut hotlist,
        format_args!("# mu_0 = {mu_0:.4}, player_trio_cap = {PLAYER_TRIO_CAP:.0}\n\n"),
    );
    let mut hotlist_trios = 0usize;
    for r in ranked {
        let name = format!("hot_{}_{}_{}", r.trio[0], r.trio[1], r.trio[2]);
        let _ = std::fmt::Write::write_fmt(
            &mut hotlist,
            format_args!(
                "[[deck]]\nname = \"{name}\"\nshare_code = \"{}\"\nweight = {:.3}\ntags = [\"hotlist\", \"eb_opp_{:.3}\", \"eb_pil_{:.3}\", \"neff_{:.1}\"]\n\n",
                r.code, r.weight, r.eb_opp, r.eb_pil, r.n_eff_max
            ),
        );
        hotlist_trios += 1;
    }

    (overlay, hotlist, overlay_decks, hotlist_trios, mu_0)
}

fn parse_deck_from_match_start(v: &Value) -> Option<([u32; 3], [u32; 30], String)> {
    let deck = v.get("deck")?;
    let ch_arr = deck.get("characters")?.as_array()?;
    let cd_arr = deck.get("cards")?.as_array()?;
    if ch_arr.len() != 3 || cd_arr.len() != 30 {
        return None;
    }
    let mut chars = [0u32; 3];
    for (i, cv) in ch_arr.iter().enumerate() {
        chars[i] = cv.as_u64()? as u32;
    }
    let mut cards = [0u32; 30];
    for (i, cv) in cd_arr.iter().enumerate() {
        cards[i] = cv.as_u64()? as u32;
    }
    verify_deck_parts(&REGISTRY_V2, &chars, &cards).ok()?;
    let code = encode_share_code(&chars, &cards).ok()?;
    if contains_block_word(&code) {
        return None;
    }
    Some((chars, cards, code))
}

fn scan_think_logs(
    matches_dir: &Path,
    stem_to_player: &HashMap<String, String>,
    room_to_player: &HashMap<i64, String>,
    stem_to_deck_source: &HashMap<String, String>,
) -> ThinkScanResult {
    let mut card_dv: HashMap<u32, CardMarkout> = HashMap::new();
    let mut tag_sharp: BTreeMap<String, TagSharpness> = BTreeMap::new();
    let mut pilot_matches: Vec<PilotMatch> = Vec::new();
    let mut dropped_legacy = 0usize;
    let mut health = LiveHealthStats::default();

    let Ok(entries) = fs::read_dir(matches_dir) else {
        return ThinkScanResult::default();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".think.jsonl"))
        })
        .collect();
    // Chronological filename sort (`YYYYMMDD-HHMMSS_...`) ensures `.rev()` picks newest bot decks.
    paths.sort();

    for path in paths {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let mut cur_tag = "unknown".to_string();
        let mut file_legacy = false;
        let mut file_deck: Option<([u32; 3], [u32; 30], String)> = None;
        let mut file_room_id: Option<i64> = None;
        let mut file_end: Option<(bool, u64, u64, Option<i64>)> = None;
        let mut file_search_budget: Option<u64> = None;
        let mut file_deck_source: Option<String> = None;
        let mut file_policy_fallback: u64 = 0;
        let mut file_mask_drift: u64 = 0;
        let mut file_opp_unseen_end: Option<u64> = None;
        let mut file_opp_unseen_turns: u64 = 0;

        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(t) else {
                continue;
            };
            let rec_type = v.get("type").and_then(Value::as_str).unwrap_or("");
            if rec_type == "match_start" || rec_type == "meta" {
                let arch = v.get("arch").and_then(Value::as_str);
                let ckpt = v.get("checkpoint").and_then(Value::as_str);
                let tag = v.get("tag").and_then(Value::as_str);
                let upd = v
                    .get("checkpoint_update")
                    .or_else(|| v.get("checkpoint_upd"))
                    .and_then(Value::as_u64);
                file_legacy = is_legacy_era(arch, ckpt, tag, upd);
                if let Some(tag_s) = tag
                    && !tag_s.is_empty()
                {
                    cur_tag = tag_s.to_string();
                } else if let Some(ckpt_s) = ckpt
                    && !ckpt_s.is_empty()
                {
                    let fname = Path::new(ckpt_s)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(ckpt_s);
                    cur_tag = fname
                        .trim_end_matches(".safetensors")
                        .trim_end_matches(".ema")
                        .to_string();
                }
                if rec_type == "match_start" {
                    file_deck = parse_deck_from_match_start(&v);
                    file_room_id = v.get("room_id").and_then(Value::as_i64);
                    // Read `match_start.search.num_worlds` & `sims_per_world` (tolerate legacy logs missing `search`).
                    if let Some(search_obj) = v.get("search") {
                        let nw = search_obj.get("num_worlds").and_then(Value::as_u64);
                        let spw = search_obj.get("sims_per_world").and_then(Value::as_u64);
                        if let (Some(nw), Some(spw)) = (nw, spw)
                            && nw > 0
                            && spw > 0
                        {
                            file_search_budget = Some(nw.saturating_mul(spw));
                        }
                    }
                    if let Some(ds) = v.get("deck_source").and_then(Value::as_str)
                        && !ds.is_empty()
                    {
                        file_deck_source = Some(ds.to_string());
                    }
                }
                continue;
            }
            if rec_type == "match_end" {
                if let Some(md) = v.get("mask_drift_count").and_then(Value::as_u64) {
                    file_mask_drift = file_mask_drift.max(md);
                }
                if let Some(ou) = v.get("opp_unseen_appended").and_then(Value::as_u64) {
                    file_opp_unseen_end = Some(ou);
                }
                let final_round = v.get("final_round").and_then(Value::as_u64).unwrap_or(0);
                let rpc_count = v.get("rpc_count").and_then(Value::as_u64).unwrap_or(0);
                let bot_won = match v.get("outcome").and_then(Value::as_str) {
                    Some("WIN" | "win" | "W") => Some(true),
                    Some("LOSS" | "loss" | "L") => Some(false),
                    _ => {
                        if let (Some(w), Some(me)) = (
                            v.get("winner").and_then(Value::as_u64),
                            v.get("my_who").and_then(Value::as_u64),
                        ) {
                            if w == 0 || w == 1 {
                                Some(w == me)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                };
                if let Some(won) = bot_won {
                    let rid = v.get("room_id").and_then(Value::as_i64).or(file_room_id);
                    file_end = Some((won, final_round, rpc_count, rid));
                }
                continue;
            }
            let mode = v.get("mode").and_then(Value::as_str).unwrap_or("");
            let phase = v.get("phase").and_then(Value::as_u64).unwrap_or(0);
            if mode == "policy_fallback" && !file_legacy {
                file_policy_fallback = file_policy_fallback.saturating_add(1);
            }
            if !file_legacy
                && let Some(ou) = v
                    .get("search_stats")
                    .and_then(|s| s.get("opp_unseen_appended"))
                    .and_then(Value::as_u64)
            {
                file_opp_unseen_turns = file_opp_unseen_turns.saturating_add(ou);
            }
            if mode == "so_ismcts" && phase == 3 && !file_legacy {
                health.so_p3_searches = health.so_p3_searches.saturating_add(1);
                if let Some(sims) = v
                    .get("sims_used")
                    .or_else(|| v.get("sims"))
                    .and_then(Value::as_u64)
                {
                    if sims == 0 {
                        health.so_p3_zero_sims = health.so_p3_zero_sims.saturating_add(1);
                    }
                    if let Some(budget) = file_search_budget {
                        health.so_p3_budget_util_sum +=
                            ((sims as f64) / (budget.max(1) as f64)).clamp(0.0, 1.0);
                        health.so_p3_budget_util_n = health.so_p3_budget_util_n.saturating_add(1);
                    }
                }
                // Tolerate legacy logs without `search_stats` / `carryover_hit`.
                if let Some(hit) = v
                    .get("search_stats")
                    .and_then(|s| s.get("carryover_hit"))
                    .or_else(|| v.get("carryover_hit"))
                    .and_then(Value::as_bool)
                {
                    health.carryover_seen = health.carryover_seen.saturating_add(1);
                    if hit {
                        health.carryover_hits = health.carryover_hits.saturating_add(1);
                    }
                }
                if let (Some(qv), Some(vp)) = (
                    v.get("q_minus_v").and_then(Value::as_f64),
                    v.get("v_pub").and_then(Value::as_f64),
                ) {
                    let ts = tag_sharp.entry(cur_tag.clone()).or_default();
                    ts.count += 1;
                    ts.sum_q_minus_v += qv;
                    ts.sum_v_pub += vp;
                }
            }
            let round = v.get("round").and_then(Value::as_u64).unwrap_or(0);
            if !file_legacy
                && round >= 1
                && let (Some(prev_minus_curr), Some(arr)) = (
                    v.get("prev_v_minus_curr_v").and_then(Value::as_f64),
                    v.get("opp_newly_revealed_oids").and_then(Value::as_array),
                )
            {
                // Log stores `prev_v - curr_v`, so `Delta-V = curr_v - prev_v = -prev_v_minus_curr_v`.
                let dv = -prev_minus_curr;
                if dv.is_finite() {
                    for oid_v in arr {
                        if let Some(oid) = oid_v.as_u64() {
                            let cm = card_dv.entry(oid as u32).or_default();
                            cm.count += 1;
                            cm.sum_dv += dv;
                        }
                    }
                }
            }
        }

        if !file_legacy {
            health.policy_fallback_count = health
                .policy_fallback_count
                .saturating_add(file_policy_fallback);
            health.mask_drift_total = health.mask_drift_total.saturating_add(file_mask_drift);
            health.opp_unseen_appended_total = health
                .opp_unseen_appended_total
                .saturating_add(file_opp_unseen_end.unwrap_or(file_opp_unseen_turns));
        }

        if let Some((bot_won, final_round, rpc_count, rid)) = file_end
            && final_round >= 2
            && rpc_count >= 6
        {
            if file_legacy {
                dropped_legacy += 1;
            } else if let Some((chars, cards, share_code)) = file_deck {
                let file_stem = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.trim_end_matches(".think.jsonl"));
                let effective_deck_source = file_deck_source.as_deref().or_else(|| {
                    file_stem.and_then(|s| stem_to_deck_source.get(s).map(String::as_str))
                });
                if let Some(ds) = effective_deck_source {
                    let entry = health.deck_source_wl.entry(ds.to_string()).or_default();
                    if bot_won {
                        entry.0 = entry.0.saturating_add(1);
                    }
                    entry.1 = entry.1.saturating_add(1);
                }
                let player_key = file_stem
                    .and_then(|s| stem_to_player.get(s))
                    .or_else(|| rid.and_then(|r| room_to_player.get(&r)))
                    .cloned()
                    .unwrap_or_else(|| "__anon__".to_string());
                pilot_matches.push(PilotMatch {
                    chars,
                    cards,
                    share_code,
                    trio_key: canonical_trio(chars),
                    bot_won,
                    player_key,
                });
            }
        }
    }

    let mut shocks: Vec<(u32, u64, f64)> = card_dv
        .into_iter()
        .filter(|(_, cm)| cm.count >= 5)
        .map(|(oid, cm)| (oid, cm.count, cm.sum_dv / (cm.count as f64)))
        .collect();
    shocks.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.1.cmp(&a.1)));
    ThinkScanResult {
        pilot_matches,
        dropped_legacy,
        top_shocks: shocks,
        tag_sharpness: tag_sharp,
        health,
    }
}

fn ingest_stolen_text(raw: &str) -> (Vec<CleanMatch>, usize, usize, usize, usize, usize, usize) {
    let mut kept = Vec::new();
    let mut total = 0usize;
    let mut dropped_legacy = 0usize;
    let mut dropped_forfeit = 0usize;
    let mut dropped_short = 0usize;
    let mut dropped_draw = 0usize;
    let mut dropped_invalid = 0usize;
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        total += 1;
        let Ok(v) = serde_json::from_str::<Value>(t) else {
            dropped_invalid += 1;
            continue;
        };
        if !is_clean_stolen_row(&v) {
            let is_forfeit = v
                .get("is_instant_forfeit")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let reason = v
                .get("decision")
                .or_else(|| v.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if is_forfeit || reason == "swap_forfeit" || reason == "keep_forfeit" {
                dropped_forfeit += 1;
            } else {
                dropped_short += 1;
            }
            continue;
        }
        match parse_clean_match(&v) {
            Ok(m) => kept.push(m),
            Err("legacy") => dropped_legacy += 1,
            Err("forfeit") => dropped_forfeit += 1,
            Err("short") => dropped_short += 1,
            Err("draw") => dropped_draw += 1,
            Err(_) => dropped_invalid += 1,
        }
    }
    (
        kept,
        total,
        dropped_legacy,
        dropped_forfeit,
        dropped_short,
        dropped_draw,
        dropped_invalid,
    )
}

pub fn run_ingest_live(root: &Path, args: &[String]) -> Result<(), String> {
    let mut stolen_path = root.join("runs/stolen_decks.jsonl");
    let mut matches_dir = root.join("runs/matches");
    let mut overlay_out = root.join("runs/live_meta_overlay.toml");
    let mut hotlist_out = root.join("runs/v8_hotlist.toml");
    let mut max_decks_per_trio_overlay = MAX_DECKS_PER_TRIO_OVERLAY;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--stolen" => {
                i += 1;
                stolen_path = PathBuf::from(args.get(i).ok_or("--stolen requires a path")?);
            }
            "--matches-dir" => {
                i += 1;
                matches_dir = PathBuf::from(args.get(i).ok_or("--matches-dir requires a path")?);
            }
            "--overlay-out" => {
                i += 1;
                overlay_out = PathBuf::from(args.get(i).ok_or("--overlay-out requires a path")?);
            }
            "--hotlist-out" => {
                i += 1;
                hotlist_out = PathBuf::from(args.get(i).ok_or("--hotlist-out requires a path")?);
            }
            "--max-decks-per-trio-overlay" => {
                i += 1;
                let raw_n = args
                    .get(i)
                    .ok_or("--max-decks-per-trio-overlay requires a positive integer")?;
                let parsed = raw_n.parse::<usize>().map_err(|_| {
                    format!("invalid --max-decks-per-trio-overlay value: `{raw_n}`")
                })?;
                if parsed == 0 {
                    return Err("--max-decks-per-trio-overlay must be >= 1".to_string());
                }
                max_decks_per_trio_overlay = parsed;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cargo xtask ingest-live [--stolen runs/stolen_decks.jsonl] [--matches-dir runs/matches] [--overlay-out runs/live_meta_overlay.toml] [--hotlist-out runs/v8_hotlist.toml] [--max-decks-per-trio-overlay 6]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown ingest-live option: `{other}`")),
        }
        i += 1;
    }

    let raw = fs::read_to_string(&stolen_path)
        .map_err(|e| format!("failed to read {}: {e}", stolen_path.display()))?;
    let (
        kept,
        total_rows,
        dropped_legacy,
        dropped_forfeit,
        dropped_short,
        dropped_draw,
        dropped_invalid,
    ) = ingest_stolen_text(&raw);

    let (stem_to_player, room_to_player, stem_to_deck_source) = build_stolen_join_maps(&kept);
    let think = scan_think_logs(
        &matches_dir,
        &stem_to_player,
        &room_to_player,
        &stem_to_deck_source,
    );

    let (overlay_toml, hotlist_toml, overlay_decks, hotlist_trios, mu_0) =
        build_overlay_and_hotlist(&kept, &think.pilot_matches, max_decks_per_trio_overlay);
    write_atomic(&overlay_out, &overlay_toml)?;
    write_atomic(&hotlist_out, &hotlist_toml)?;

    let report = IngestReport {
        total_rows,
        kept_matches: kept.len(),
        kept_pilot_matches: think.pilot_matches.len(),
        dropped_legacy,
        dropped_pilot_legacy: think.dropped_legacy,
        dropped_forfeit,
        dropped_short,
        dropped_draw,
        dropped_invalid,
        overlay_decks,
        hotlist_trios,
        mu_0,
        top_shocks: think.top_shocks,
        tag_sharpness: think.tag_sharpness,
        health: think.health,
    };

    println!(
        "[ingest-live] rows={} kept(opp={}, pilot={}) dropped(legacy_opp={}, legacy_pilot={}, forfeit={}, short={}, draw={}, invalid={}) mu_0={:.4}",
        report.total_rows,
        report.kept_matches,
        report.kept_pilot_matches,
        report.dropped_legacy,
        report.dropped_pilot_legacy,
        report.dropped_forfeit,
        report.dropped_short,
        report.dropped_draw,
        report.dropped_invalid,
        report.mu_0
    );
    println!(
        "[ingest-live] wrote {} ({} decks) & {} ({} trios)",
        overlay_out.display(),
        report.overlay_decks,
        hotlist_out.display(),
        report.hotlist_trios
    );
    if !report.tag_sharpness.is_empty() {
        println!("[ingest-live] Same-round E[Q - V_pub] sharpness by tag (so_ismcts, phase=3):");
        for (tag, ts) in &report.tag_sharpness {
            let n = ts.count.max(1) as f64;
            println!(
                "  {tag:<16} n={:>6} | E[Q-V]={:+.4} | E[V]={:+.4}",
                ts.count,
                ts.sum_q_minus_v / n,
                ts.sum_v_pub / n
            );
        }
    }
    if !report.top_shocks.is_empty() {
        println!("[ingest-live] Top card-conditional Delta-V shock cards (n>=5):");
        for (oid, cnt, mean_dv) in report.top_shocks.iter().take(10) {
            println!("  oid={oid} | n={cnt:>4} | E[dV]={mean_dv:+.4}");
        }
    }
    print_live_health_gate(&report.health);
    let universal_path = root.join("decks/universal_v6.toml");
    if universal_path.is_file() {
        print_coverage_alarm(
            "decks/universal_v6.toml",
            &universal_path,
            COVERAGE_MIN_SHARE,
        );
    }
    if overlay_out.is_file() {
        let label = overlay_out.to_string_lossy();
        print_coverage_alarm(&label, &overlay_out, COVERAGE_MIN_SHARE);
    }
    Ok(())
}

fn build_stolen_join_maps(
    kept: &[CleanMatch],
) -> (
    HashMap<String, String>,
    HashMap<i64, String>,
    HashMap<String, String>,
) {
    let mut stem_to_player: HashMap<String, String> = HashMap::new();
    let mut room_to_player: HashMap<i64, String> = HashMap::new();
    let mut stem_to_deck_source: HashMap<String, String> = HashMap::new();
    for m in kept {
        if let Some(stem) = m.game_log_stem.as_ref() {
            stem_to_player
                .entry(stem.clone())
                .and_modify(|existing| {
                    if existing != &m.player_key {
                        *existing = "__anon__".to_string();
                    }
                })
                .or_insert_with(|| m.player_key.clone());
            if let Some(ds) = m.deck_source.as_ref() {
                stem_to_deck_source
                    .entry(stem.clone())
                    .or_insert_with(|| ds.clone());
            }
        }
        if let Some(rid) = m.room_id {
            room_to_player
                .entry(rid)
                .and_modify(|existing| {
                    if existing != &m.player_key {
                        *existing = "__anon__".to_string();
                    }
                })
                .or_insert_with(|| m.player_key.clone());
        }
    }
    (stem_to_player, room_to_player, stem_to_deck_source)
}

#[derive(Debug, Default)]
pub(crate) struct CoverageAlarm {
    pub total_decks: usize,
    pub total_chars: usize,
    pub total_blessings: usize,
    pub total_actions: usize,
    pub starved_chars: Vec<(u32, usize)>,
    pub starved_blessings: Vec<(u32, usize)>,
    pub starved_actions: Vec<(u32, usize)>,
}

/// Compute obtainable Characters, Blessings, and Action Cards appearing in strictly fewer than
/// `min_share` fraction of decks in `pool` (presence-based per deck).
pub(crate) fn compute_coverage_alarm(pool: &DeckPool, min_share: f64) -> CoverageAlarm {
    let total_decks = pool.decks.len();
    let mut char_decks: HashMap<u32, usize> = HashMap::new();
    let mut card_decks: HashMap<u32, usize> = HashMap::new();
    let mut seen_cards: HashSet<u32> = HashSet::with_capacity(30);
    for d in &pool.decks {
        for &cid in &d.characters {
            *char_decks.entry(cid).or_insert(0) += 1;
        }
        seen_cards.clear();
        for &cid in &d.cards {
            if seen_cards.insert(cid) {
                *card_decks.entry(cid).or_insert(0) += 1;
            }
        }
    }

    let mut out = CoverageAlarm {
        total_decks,
        ..CoverageAlarm::default()
    };
    let is_starved = |cnt: usize| -> bool {
        if total_decks == 0 {
            return true;
        }
        (cnt as f64) / (total_decks as f64) < min_share
    };

    for ch in REGISTRY_V2.characters {
        let oid = ch.official_id;
        if oid == 0 || official_to_share_id(oid).is_none() {
            continue;
        }
        out.total_chars += 1;
        let cnt = char_decks.get(&oid).copied().unwrap_or(0);
        if is_starved(cnt) {
            out.starved_chars.push((oid, cnt));
        }
    }
    for ed in REGISTRY_V2.entities {
        let oid = ed.official_id;
        if oid == 0 || !is_obtainable_action_card(ed) {
            continue;
        }
        let cnt = card_decks.get(&oid).copied().unwrap_or(0);
        if (ed.tags & tag_bit::BLESSING) != 0 {
            out.total_blessings += 1;
            if is_starved(cnt) {
                out.starved_blessings.push((oid, cnt));
            }
        } else {
            out.total_actions += 1;
            if is_starved(cnt) {
                out.starved_actions.push((oid, cnt));
            }
        }
    }
    let sort_fn = |v: &mut Vec<(u32, usize)>| v.sort_by_key(|&(oid, cnt)| (cnt, oid));
    sort_fn(&mut out.starved_chars);
    sort_fn(&mut out.starved_blessings);
    sort_fn(&mut out.starved_actions);
    out
}

fn fmt_sample(items: &[(u32, usize)], limit: usize) -> String {
    if items.is_empty() {
        return "none".to_string();
    }
    let mut parts: Vec<String> = items
        .iter()
        .take(limit)
        .map(|(oid, cnt)| format!("{oid}:{cnt}"))
        .collect();
    if items.len() > limit {
        parts.push(format!("...+{}", items.len() - limit));
    }
    parts.join(", ")
}

fn format_live_health_gate_lines(h: &LiveHealthStats) -> Vec<String> {
    let mut lines = Vec::new();
    if h.so_p3_searches > 0 {
        let zero_rate = (h.so_p3_zero_sims as f64) / (h.so_p3_searches as f64);
        let util_str = if h.so_p3_budget_util_n > 0 {
            format!(
                "{:.1}%",
                (h.so_p3_budget_util_sum / (h.so_p3_budget_util_n as f64)) * 100.0
            )
        } else {
            "n/a".to_string()
        };
        let carry_str = if h.carryover_seen > 0 {
            format!(
                "{:.1}% ({}/{})",
                (h.carryover_hits as f64) / (h.carryover_seen as f64) * 100.0,
                h.carryover_hits,
                h.carryover_seen
            )
        } else {
            "n/a".to_string()
        };
        let mut status = "OK";
        if zero_rate > 0.05
            || (h.so_p3_budget_util_n >= 20
                && h.so_p3_budget_util_sum / (h.so_p3_budget_util_n as f64) < 0.25)
        {
            status = "WARN";
        }
        lines.push(format!(
            "[HEALTH-GATE] {status} so_ismcts(phase=3): n={} zero_sims={:.2}% budget_util={util_str} carryover={carry_str}",
            h.so_p3_searches,
            zero_rate * 100.0
        ));
    }
    if h.so_p3_searches > 0
        || h.policy_fallback_count > 0
        || h.mask_drift_total > 0
        || h.opp_unseen_appended_total > 0
    {
        let safety_status = if h.mask_drift_total > 0 || h.opp_unseen_appended_total > 0 {
            "WARN"
        } else {
            "OK"
        };
        lines.push(format!(
            "[HEALTH-GATE] {safety_status} safety: policy_fallback={} mask_drift_count={} opp_unseen_appended={}",
            h.policy_fallback_count, h.mask_drift_total, h.opp_unseen_appended_total
        ));
    }
    let qualified: Vec<(&str, u64, u64, f64)> = h
        .deck_source_wl
        .iter()
        .filter(|&(_, &(_, tot))| tot >= 15)
        .map(|(k, &(w, tot))| (k.as_str(), w, tot, (w as f64) / (tot as f64)))
        .collect();
    if qualified.len() >= 2 {
        let mut min_s = qualified[0];
        let mut max_s = qualified[0];
        for &q in &qualified[1..] {
            if q.3 < min_s.3 {
                min_s = q;
            }
            if q.3 > max_s.3 {
                max_s = q;
            }
        }
        let gap_pp = (max_s.3 - min_s.3) * 100.0;
        let status = if gap_pp >= 12.0 { "WARN" } else { "OK" };
        lines.push(format!(
            "[HEALTH-GATE] {status} deck_source_wr_gap: {:.1} pp ({}={:.1}% [n={}] vs {}={:.1}% [n={}])",
            gap_pp,
            max_s.0,
            max_s.3 * 100.0,
            max_s.2,
            min_s.0,
            min_s.3 * 100.0,
            min_s.2
        ));
    }
    lines
}

fn print_live_health_gate(h: &LiveHealthStats) {
    for line in format_live_health_gate_lines(h) {
        println!("{line}");
    }
}

pub(crate) fn print_coverage_alarm_for_pool(label: &str, pool: &DeckPool, min_share: f64) {
    let alarm = compute_coverage_alarm(pool, min_share);
    let pct = min_share * 100.0;
    let zero_chars = alarm.starved_chars.iter().filter(|&&(_, c)| c == 0).count();
    let zero_bless = alarm
        .starved_blessings
        .iter()
        .filter(|&&(_, c)| c == 0)
        .count();
    let zero_acts = alarm
        .starved_actions
        .iter()
        .filter(|&&(_, c)| c == 0)
        .count();
    println!(
        "[coverage-alarm] {label} ({} decks, <{pct:.1}%): chars={}/{} (0-cov={zero_chars}) [{}] | blessings={}/{} (0-cov={zero_bless}) [{}] | actions={}/{} (0-cov={zero_acts}) [{}]",
        alarm.total_decks,
        alarm.starved_chars.len(),
        alarm.total_chars,
        fmt_sample(&alarm.starved_chars, 6),
        alarm.starved_blessings.len(),
        alarm.total_blessings,
        fmt_sample(&alarm.starved_blessings, 6),
        alarm.starved_actions.len(),
        alarm.total_actions,
        fmt_sample(&alarm.starved_actions, 8),
    );
}

pub(crate) fn print_coverage_alarm(label: &str, path: &Path, min_share: f64) {
    match DeckPool::from_file(&REGISTRY_V2, path) {
        Ok(pool) => print_coverage_alarm_for_pool(label, &pool, min_share),
        Err(e) => eprintln!("[coverage-alarm] WARNING: failed to load {label}: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::deck_pool::{DeckPool, EMBEDDED_META_TOML};

    #[test]
    fn ingest_filters_forfeits_strips_pii_and_writes_atomically() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let d0 = &pool.decks[0];
        let code0 = encode_share_code(&d0.characters, &d0.cards).expect("encode");

        let raw = format!(
            "{{\"reason\":\"swap_forfeit\",\"is_instant_forfeit\":true,\"final_round\":0,\"rpc_count\":1,\"opp_share_code\":\"{code0}\",\"opp_name\":\"secret_handle\",\"room_id\":9001}}\n\
             {{\"reason\":\"swap_loss\",\"is_instant_forfeit\":false,\"final_round\":1,\"rpc_count\":3,\"opp_share_code\":\"{code0}\",\"opp_name\":\"secret_handle\"}}\n\
             {{\"outcome\":\"DRAW\",\"is_instant_forfeit\":false,\"final_round\":4,\"rpc_count\":20,\"opp_share_code\":\"{code0}\"}}\n\
             {{\"arch\":\"v5.0-compact\",\"outcome\":\"LOSS\",\"is_instant_forfeit\":false,\"final_round\":4,\"rpc_count\":20,\"opp_share_code\":\"{code0}\"}}\n\
             {{\"reason\":\"swap_loss\",\"is_instant_forfeit\":false,\"final_round\":5,\"rpc_count\":42,\"opp_share_code\":\"{code0}\",\"opp_name\":\"secret_handle\",\"room_id\":9999,\"uid\":\"guest-12345\"}}\n"
        );
        let (kept, total, drop_l, drop_f, drop_s, drop_d, drop_i) = ingest_stolen_text(&raw);
        assert_eq!(total, 5);
        assert_eq!(kept.len(), 1);
        assert_eq!(drop_l, 1);
        assert_eq!(drop_f, 1);
        assert_eq!(drop_s, 1);
        assert_eq!(drop_d, 1);
        assert_eq!(drop_i, 0);

        let (overlay, hotlist, n_ov, n_hot, _) =
            build_overlay_and_hotlist(&kept, &[], MAX_DECKS_PER_TRIO_OVERLAY);
        assert_eq!(n_ov, 1);
        assert_eq!(n_hot, 1);
        for banned in ["secret_handle", "9999", "guest-12345", "9001"] {
            assert!(
                !overlay.contains(banned),
                "PII leaked into overlay: {banned}"
            );
            assert!(
                !hotlist.contains(banned),
                "PII leaked into hotlist: {banned}"
            );
        }

        let tmp_dir =
            std::env::temp_dir().join(format!("retaim_ingest_test_{}", std::process::id()));
        let out_p = tmp_dir.join("overlay.toml");
        write_atomic(&out_p, &overlay).expect("atomic write");
        let loaded = DeckPool::from_file(&REGISTRY_V2, &out_p).expect("parse written overlay");
        assert_eq!(loaded.decks.len(), 1);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn player_cap_lifo_recency_and_trio_mass_invariance() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let base = &pool.decks[0];
        let trio = canonical_trio(base.characters);

        // Build 4 distinct legal card lists for the same trio by swapping non-legend cards.
        let mut codes: Vec<([u32; 30], String)> = Vec::new();
        let mut seen = HashSet::new();
        let mut base_sorted = base.cards;
        base_sorted.sort_unstable();
        seen.insert(base_sorted);
        codes.push((
            base.cards,
            encode_share_code(&base.characters, &base.cards).unwrap(),
        ));
        let mut alt_candidates = Vec::new();
        for ed in REGISTRY_V2.entities {
            let is_valid_evt = ed.official_id != 0
                && ed.kind == retaim_core::v2::types::EntityKind::EventCard
                && (ed.tags & retaim_core::v2::types::tag_bit::LEGEND) == 0
                && !base.cards.contains(&ed.official_id);
            if is_valid_evt {
                alt_candidates.push(ed.official_id);
            }
        }
        let replace_idx = base
            .cards
            .iter()
            .position(|&c| {
                REGISTRY_V2.find_entity(c).is_some_and(|i| {
                    let ed = &REGISTRY_V2.entities[i as usize];
                    ed.kind == retaim_core::v2::types::EntityKind::EventCard
                        && (ed.tags & retaim_core::v2::types::tag_bit::LEGEND) == 0
                })
            })
            .expect("replaceable event card");
        for alt in alt_candidates {
            if codes.len() >= 4 {
                break;
            }
            let mut c = base.cards;
            c[replace_idx] = alt;
            if verify_deck_parts(&REGISTRY_V2, &base.characters, &c).is_ok() {
                let mut s = c;
                s.sort_unstable();
                if seen.insert(s)
                    && let Ok(sc) = encode_share_code(&base.characters, &c)
                    && !contains_block_word(&sc)
                {
                    codes.push((c, sc));
                }
            }
        }
        assert_eq!(codes.len(), 4);

        // Player "spammer" plays 30 games with deck 0 (oldest), then decks 1, 2, 3 arrive last.
        // Because `PLAYER_TRIO_CAP = 6`, trio `n_eff` must be 6.0 (NOT 33.0), and LIFO must pick
        // decks 3, 2, 1 (dropping oldest deck 0!).
        let mut matches = Vec::new();
        for _ in 0..30 {
            matches.push(CleanMatch {
                chars: base.characters,
                cards: codes[0].0,
                share_code: codes[0].1.clone(),
                trio_key: trio,
                bot_won: true,
                final_round: 4,
                player_key: "spammer".to_string(),
                room_id: None,
                game_log_stem: None,
                deck_source: None,
            });
        }
        for (cards_i, code_i) in codes.iter().take(4).skip(1) {
            matches.push(CleanMatch {
                chars: base.characters,
                cards: *cards_i,
                share_code: code_i.clone(),
                trio_key: trio,
                bot_won: true,
                final_round: 4,
                player_key: "spammer".to_string(),
                room_id: None,
                game_log_stem: None,
                deck_source: None,
            });
        }
        let (overlay_3, _, n_ov_3, _, _) = build_overlay_and_hotlist(&matches, &[], 3);
        let (_, _, n_ov_4, _, _) = build_overlay_and_hotlist(&matches, &[], 6);
        assert_eq!(
            n_ov_4, 4,
            "custom max_decks_per_trio_overlay=6 must retain all 4 unique decks"
        );
        assert_eq!(n_ov_3, 3);
        assert!(
            !overlay_3.contains(&codes[0].1),
            "oldest deck 0 must be evicted by LIFO"
        );
        for (i, (_, code_i)) in codes.iter().enumerate().take(4).skip(1) {
            assert!(
                overlay_3.contains(code_i),
                "newest deck {i} must be retained"
            );
        }
        assert!(!overlay_3.contains("spammer"));
        let p3 = DeckPool::from_toml_str(&REGISTRY_V2, "ov3", &overlay_3).expect("parse ov3");
        let sum_w3: f64 = p3.decks.iter().map(|d| d.weight as f64).sum();
        let expected_w = (1.0 + PLAYER_TRIO_CAP)
            .powf(OVERLAY_TRIO_EXP)
            .clamp(OVERLAY_TRIO_MIN_W, OVERLAY_TRIO_MAX_W);
        assert!(
            (sum_w3 - expected_w).abs() < 0.02,
            "trio mass must equal {expected_w:.3}, got {sum_w3:.3}"
        );

        // Same 33 games with only 1 unique deck -> total trio weight must remain identical.
        let same_1: Vec<CleanMatch> = matches
            .iter()
            .map(|m| CleanMatch {
                cards: codes[0].0,
                share_code: codes[0].1.clone(),
                ..m.clone()
            })
            .collect();
        let (overlay_1, _, n_ov_1, _, _) =
            build_overlay_and_hotlist(&same_1, &[], MAX_DECKS_PER_TRIO_OVERLAY);
        assert_eq!(n_ov_1, 1);
        let p1 = DeckPool::from_toml_str(&REGISTRY_V2, "ov1", &overlay_1).expect("parse ov1");
        let sum_w1: f64 = p1.decks.iter().map(|d| d.weight as f64).sum();
        assert!(
            (sum_w1 - sum_w3).abs() < 0.02,
            "1-list mass {sum_w1:.3} must match 3-list mass {sum_w3:.3}"
        );
    }

    #[test]
    fn markout_scan_aggregates_card_dv_and_tag_sharpness() {
        let tmp_dir =
            std::env::temp_dir().join(format!("retaim_markout_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);
        let sample = tmp_dir.join("m1.think.jsonl");
        let mut lines = String::from("{\"type\":\"meta\",\"tag\":\"v7-test\"}\n");
        for _ in 0..5 {
            lines.push_str(
                "{\"mode\":\"so_ismcts\",\"phase\":3,\"round\":2,\"v_pub\":0.4,\"q_minus_v\":-0.1,\"prev_v_minus_curr_v\":0.3,\"opp_newly_revealed_oids\":[330015]}\n",
            );
        }
        fs::write(&sample, lines).expect("write sample think.jsonl");
        let scan = scan_think_logs(&tmp_dir, &HashMap::new(), &HashMap::new(), &HashMap::new());
        assert_eq!(scan.top_shocks.len(), 1);
        assert_eq!(scan.top_shocks[0].0, 330015);
        assert_eq!(scan.top_shocks[0].1, 5);
        assert!((scan.top_shocks[0].2 - (-0.3)).abs() < 1e-6);
        let ts = &scan.tag_sharpness["v7-test"];
        assert_eq!(ts.count, 5);
        assert!((ts.sum_q_minus_v / 5.0 - (-0.1)).abs() < 1e-6);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn pilot_wr_join_skips_legacy_eras_and_produces_dynamic_hotlist_weights() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let d_good = &pool.decks[0];
        let d_bad = &pool.decks[1];
        let code_good = encode_share_code(&d_good.characters, &d_good.cards).unwrap();

        let tmp_dir =
            std::env::temp_dir().join(format!("retaim_pilot_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);

        // One legacy v5 win (must be ignored) + 12 v7 pilot losses on d_bad across 3 players.
        let mut room_to_player = HashMap::new();
        for i in 0..12i64 {
            let rid = 5000 + i;
            room_to_player.insert(rid, format!("player_secret_{}", i % 3));
            let cards_json = serde_json::to_string(&d_bad.cards.to_vec()).unwrap();
            let chars_json = serde_json::to_string(&d_bad.characters.to_vec()).unwrap();
            let body = format!(
                "{{\"type\":\"match_start\",\"arch\":\"v7.0-test\",\"room_id\":{rid},\"my_who\":0,\"deck\":{{\"characters\":{chars_json},\"cards\":{cards_json}}}}}\n\
                 {{\"type\":\"match_end\",\"room_id\":{rid},\"my_who\":0,\"winner\":1,\"outcome\":\"LOSS\",\"final_round\":4,\"rpc_count\":22}}\n"
            );
            fs::write(
                tmp_dir.join(format!("20261224-0100{i:02}_r{rid}.think.jsonl")),
                body,
            )
            .unwrap();
        }
        {
            let cards_json = serde_json::to_string(&d_bad.cards.to_vec()).unwrap();
            let chars_json = serde_json::to_string(&d_bad.characters.to_vec()).unwrap();
            let body = format!(
                "{{\"type\":\"match_start\",\"arch\":\"v4.0-legacy\",\"room_id\":4001,\"my_who\":0,\"deck\":{{\"characters\":{chars_json},\"cards\":{cards_json}}}}}\n\
                 {{\"type\":\"match_end\",\"room_id\":4001,\"my_who\":0,\"winner\":0,\"outcome\":\"WIN\",\"final_round\":4,\"rpc_count\":22}}\n"
            );
            fs::write(tmp_dir.join("20261219-010000_r4001.think.jsonl"), body).unwrap();
        }

        // Verify `game_log_stem` takes priority over colliding `room_id`.
        let mut stem_to_player = HashMap::new();
        stem_to_player.insert(
            "20261224-010000_r5000".to_string(),
            "stem_winner_alpha".to_string(),
        );
        let mut colliding_room = room_to_player.clone();
        colliding_room.insert(5000, "wrong_room_beta".to_string());
        let scan = scan_think_logs(&tmp_dir, &stem_to_player, &colliding_room, &HashMap::new());
        assert_eq!(scan.dropped_legacy, 1);
        assert_eq!(scan.pilot_matches.len(), 12);
        assert_eq!(
            scan.pilot_matches[0].player_key, "stem_winner_alpha",
            "game_log_stem must override colliding room_id"
        );

        // Opponent matches: bot crushes d_good (10W-0L), so mu_0 = 0.72 (clamped).
        let opp_matches: Vec<CleanMatch> = (0..10)
            .map(|i| CleanMatch {
                chars: d_good.characters,
                cards: d_good.cards,
                share_code: code_good.clone(),
                trio_key: canonical_trio(d_good.characters),
                bot_won: true,
                final_round: 4,
                player_key: format!("opp_secret_{i}"),
                room_id: None,
                game_log_stem: None,
                deck_source: None,
            })
            .collect();

        let (_, hotlist, _, n_hot, mu_0) = build_overlay_and_hotlist(
            &opp_matches,
            &scan.pilot_matches,
            MAX_DECKS_PER_TRIO_OVERLAY,
        );
        assert_eq!(n_hot, 2);
        assert!((mu_0 - 0.72).abs() < 1e-6);
        let hp = DeckPool::from_toml_str(&REGISTRY_V2, "hot", &hotlist).expect("parse hotlist");
        let bad_trio = canonical_trio(d_bad.characters);
        let bad_name = format!("hot_{}_{}_{}", bad_trio[0], bad_trio[1], bad_trio[2]);
        assert_eq!(hp.decks[0].name, bad_name, "pilot blindspot must rank #1");
        assert!(
            hp.decks[0].weight > 2.0,
            "hotlist weight must escape 0.500 floor, got {}",
            hp.decks[0].weight
        );
        assert!(
            (hp.decks[1].weight - 0.5).abs() < 1e-3,
            "strong farm deck must sit at floor 0.500"
        );
        assert!(!hotlist.contains("player_secret_0") && !hotlist.contains("opp_secret_0"));
        assert!(!hotlist.contains("stem_winner_alpha") && !hotlist.contains("wrong_room_beta"));

        // Verify no cross-side confidence borrowing: d_good has 20W-0L vs opp (`n_opp_eff=20`)
        // and only 1 pilot loss (`n_pil_eff=1`) -> must NOT borrow `n_opp_eff`'s confidence!
        let opp_20: Vec<CleanMatch> = (0..20)
            .map(|i| CleanMatch {
                chars: d_good.characters,
                cards: d_good.cards,
                share_code: code_good.clone(),
                trio_key: canonical_trio(d_good.characters),
                bot_won: true,
                final_round: 4,
                player_key: format!("opp_farm_{i}"),
                room_id: None,
                game_log_stem: None,
                deck_source: None,
            })
            .collect();
        let single_pil_loss = vec![PilotMatch {
            chars: d_good.characters,
            cards: d_good.cards,
            share_code: code_good.clone(),
            trio_key: canonical_trio(d_good.characters),
            bot_won: false,
            player_key: "one_loss".to_string(),
        }];
        let (_, hot_no_borrow, _, _, _) =
            build_overlay_and_hotlist(&opp_20, &single_pil_loss, MAX_DECKS_PER_TRIO_OVERLAY);
        let hp_nb = DeckPool::from_toml_str(&REGISTRY_V2, "hot_nb", &hot_no_borrow).unwrap();
        // Per-side: def_pil = 0.72 - (8*0.72)/9 = 0.08, conf_pil = 1/5 = 0.20 -> weight ≈ 0.692 (<< 1.27).
        assert!(
            hp_nb.decks[0].weight < 0.75,
            "small-N pilot loss must NOT borrow large n_opp_eff confidence, got {}",
            hp_nb.decks[0].weight
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn ingest_accepts_server_legal_multi_legend_deck() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let base = &pool.decks[0];
        let mut cards = base.cards;
        let mut legends = Vec::new();
        for ed in REGISTRY_V2.entities {
            if (ed.tags & retaim_core::v2::types::tag_bit::LEGEND) != 0
                && !cards.contains(&ed.official_id)
                && ed.official_id != 0
            {
                legends.push(ed.official_id);
                if legends.len() >= 2 {
                    break;
                }
            }
        }
        assert!(legends.len() >= 2);
        // Replace first two non-legend single/duplicate slots cleanly with distinct legends.
        let mut replaced = 0usize;
        for slot in &mut cards {
            let is_leg = REGISTRY_V2.find_entity(*slot).is_some_and(|i| {
                (REGISTRY_V2.entities[i as usize].tags & retaim_core::v2::types::tag_bit::LEGEND)
                    != 0
            });
            if !is_leg {
                *slot = legends[replaced];
                replaced += 1;
                if replaced == 2 {
                    break;
                }
            }
        }
        // Only assert when deck happens to satisfy verify_deck_parts (no char-req violation).
        if verify_deck_parts(&REGISTRY_V2, &base.characters, &cards).is_ok() {
            let code = encode_share_code(&base.characters, &cards).expect("encode");
            let raw = format!(
                "{{\"outcome\":\"WIN\",\"is_instant_forfeit\":false,\"final_round\":4,\"rpc_count\":20,\"opp_share_code\":\"{code}\"}}\n"
            );
            let (kept, _, _, _, _, _, drop_i) = ingest_stolen_text(&raw);
            assert_eq!(kept.len(), 1);
            assert_eq!(drop_i, 0);
        }
    }

    #[test]
    fn coverage_alarm_flags_zero_and_starved_obtainables() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let alarm = compute_coverage_alarm(&pool, COVERAGE_MIN_SHARE);
        assert_eq!(alarm.total_decks, pool.decks.len());
        assert!(alarm.total_chars >= 100);
        assert!(alarm.total_blessings >= 2);
        assert!(alarm.total_actions >= 200);
        // A small 20-deck pool leaves most obtainable chars and action cards at 0 coverage.
        assert!(!alarm.starved_chars.is_empty());
        assert!(!alarm.starved_actions.is_empty());
        assert!(alarm.starved_chars.iter().any(|&(_, c)| c == 0));
    }

    #[test]
    fn live_health_gate_handles_modern_and_legacy_think_logs() {
        let dir =
            std::env::temp_dir().join(format!("retaim_ingest_health_gate_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let meta = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let d = &meta.decks[0];
        let chars_json = format!(
            "[{},{},{}]",
            d.characters[0], d.characters[1], d.characters[2]
        );
        let cards_json = format!(
            "[{}]",
            d.cards
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        // Modern log with match_start.search + search_stats.carryover_hit + deck_source
        let modern = format!(
            "{{\"type\":\"match_start\",\"arch\":\"v9\",\"room_id\":1,\"my_who\":0,\"deck_source\":\"stolen\",\"search\":{{\"num_worlds\":8,\"sims_per_world\":16}},\"deck\":{{\"characters\":{chars_json},\"cards\":{cards_json}}}}}\n\
             {{\"mode\":\"so_ismcts\",\"phase\":3,\"sims_used\":64,\"search_stats\":{{\"carryover_hit\":true}},\"q_minus_v\":0.01,\"v_pub\":0.2}}\n\
             {{\"mode\":\"so_ismcts\",\"phase\":3,\"sims_used\":0,\"search_stats\":{{\"carryover_hit\":false}}}}\n\
             {{\"mode\":\"fast_bypass\",\"phase\":1,\"sims_used\":0}}\n\
             {{\"type\":\"match_end\",\"outcome\":\"WIN\",\"final_round\":3,\"rpc_count\":10}}\n"
        );
        // Legacy log missing search, search_stats, carryover_hit, deck_source
        let legacy = format!(
            "{{\"type\":\"match_start\",\"arch\":\"v9\",\"room_id\":2,\"my_who\":0,\"deck\":{{\"characters\":{chars_json},\"cards\":{cards_json}}}}}\n\
             {{\"mode\":\"so_ismcts\",\"phase\":3,\"q_minus_v\":-0.02,\"v_pub\":0.1}}\n\
             {{\"type\":\"match_end\",\"outcome\":\"LOSS\",\"final_round\":3,\"rpc_count\":10}}\n"
        );
        fs::write(dir.join("20261227-000001.think.jsonl"), modern).expect("write modern");
        fs::write(dir.join("20261227-000002.think.jsonl"), legacy).expect("write legacy");
        let res = scan_think_logs(&dir, &HashMap::new(), &HashMap::new(), &HashMap::new());
        assert_eq!(res.health.so_p3_searches, 3);
        assert_eq!(res.health.so_p3_zero_sims, 1);
        assert_eq!(res.health.so_p3_budget_util_n, 2);
        assert!((res.health.so_p3_budget_util_sum - 0.5).abs() < 1e-6);
        assert_eq!(res.health.carryover_seen, 2);
        assert_eq!(res.health.carryover_hits, 1);
        assert_eq!(res.health.deck_source_wl.get("stolen"), Some(&(1, 1)));
        let lines = format_live_health_gate_lines(&res.health);
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("[HEALTH-GATE] WARN so_ismcts(phase=3):"))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_guard_colliding_room_deck_source_fallback_and_safety_counters() {
        let dir = std::env::temp_dir().join(format!("retaim_ingest_fixes_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let meta = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let d = &meta.decks[0];
        let code = encode_share_code(&d.characters, &d.cards).expect("encode");
        let chars_json = format!(
            "[{},{},{}]",
            d.characters[0], d.characters[1], d.characters[2]
        );
        let cards_json = format!(
            "[{}]",
            d.cards
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );

        // Two distinct players share room_id=777 -> room_to_player[777] must become "__anon__".
        let kept = vec![
            CleanMatch {
                chars: d.characters,
                cards: d.cards,
                share_code: code.clone(),
                trio_key: canonical_trio(d.characters),
                bot_won: true,
                final_round: 4,
                player_key: "alice".to_string(),
                room_id: Some(777),
                game_log_stem: Some("20261229-000001_room777".to_string()),
                deck_source: Some("forge".to_string()),
            },
            CleanMatch {
                chars: d.characters,
                cards: d.cards,
                share_code: code,
                trio_key: canonical_trio(d.characters),
                bot_won: false,
                final_round: 4,
                player_key: "bob".to_string(),
                room_id: Some(777),
                game_log_stem: Some("20261229-000002_room777".to_string()),
                deck_source: None,
            },
        ];
        let (stem_to_player, room_to_player, stem_to_ds) = build_stolen_join_maps(&kept);
        assert_eq!(
            room_to_player.get(&777).map(String::as_str),
            Some("__anon__")
        );
        assert_eq!(
            stem_to_ds
                .get("20261229-000001_room777")
                .map(String::as_str),
            Some("forge")
        );

        // Modern log missing match_start.deck_source falls back via game_log_stem; emits safety counters.
        let modern = format!(
            "{{\"type\":\"match_start\",\"arch\":\"v9\",\"room_id\":777,\"my_who\":0,\"deck\":{{\"characters\":{chars_json},\"cards\":{cards_json}}}}}\n\
             {{\"mode\":\"policy_fallback\",\"phase\":3}}\n\
             {{\"mode\":\"so_ismcts\",\"phase\":3,\"sims_used\":16,\"q_minus_v\":0.05,\"v_pub\":0.3}}\n\
             {{\"type\":\"match_end\",\"room_id\":777,\"my_who\":0,\"outcome\":\"WIN\",\"final_round\":4,\"rpc_count\":12,\"mask_drift_count\":2,\"opp_unseen_appended\":3}}\n"
        );
        // Legacy v5 log with 6 shock cards and tag_sharpness must NOT pollute either metric.
        let mut legacy = format!(
            "{{\"type\":\"match_start\",\"arch\":\"v5.0\",\"tag\":\"v5-old\",\"room_id\":777,\"my_who\":0,\"deck\":{{\"characters\":{chars_json},\"cards\":{cards_json}}}}}\n"
        );
        for _ in 0..6 {
            legacy.push_str(
                "{\"mode\":\"so_ismcts\",\"phase\":3,\"round\":2,\"v_pub\":0.4,\"q_minus_v\":-0.5,\"prev_v_minus_curr_v\":0.9,\"opp_newly_revealed_oids\":[330015]}\n",
            );
        }
        legacy.push_str(
            "{\"type\":\"match_end\",\"room_id\":777,\"my_who\":0,\"outcome\":\"LOSS\",\"final_round\":4,\"rpc_count\":12,\"mask_drift_count\":99,\"opp_unseen_appended\":99}\n",
        );
        fs::write(dir.join("20261229-000001_room777.think.jsonl"), modern).unwrap();
        fs::write(dir.join("20261229-000003_room777.think.jsonl"), legacy).unwrap();

        let res = scan_think_logs(&dir, &stem_to_player, &room_to_player, &stem_to_ds);
        assert_eq!(res.dropped_legacy, 1);
        assert!(
            res.top_shocks.is_empty(),
            "legacy v5 must not enter top_shocks"
        );
        assert!(
            !res.tag_sharpness.contains_key("v5-old"),
            "legacy v5 must not enter tag_sharpness"
        );
        assert_eq!(res.health.deck_source_wl.get("forge"), Some(&(1, 1)));
        assert_eq!(res.health.policy_fallback_count, 1);
        assert_eq!(res.health.mask_drift_total, 2);
        assert_eq!(res.health.opp_unseen_appended_total, 3);
        let lines = format_live_health_gate_lines(&res.health);
        assert!(lines.iter().any(|l| {
            l.contains("[HEALTH-GATE] WARN safety:")
                && l.contains("policy_fallback=1")
                && l.contains("mask_drift_count=2")
                && l.contains("opp_unseen_appended=3")
        }));
        let _ = fs::remove_dir_all(&dir);
    }
}
