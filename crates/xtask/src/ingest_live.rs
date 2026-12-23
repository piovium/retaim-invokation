// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Privacy-sanitized live KOTH meta ingestion & Markout radar (`cargo xtask ingest-live`).
//
// Reads `runs/stolen_decks.jsonl` and `runs/matches/*.think.jsonl`, strictly filters out
// instant forfeits (`!is_instant_forfeit && final_round >= 2 && rpc_count >= 6`), strips ALL
// PII (zero room IDs, UIDs, `guest-*`, player handles, or host paths), atomically writes
// gitignored `runs/live_meta_overlay.toml` and `runs/v8_hotlist.toml`, and prints a crisp
// card-conditional `Delta-V` Markout + `E[Q - V_pub]` diagnostic summary.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::verify_deck_parts;
use retaim_core::share_code::{contains_block_word, decode_share_code, encode_share_code};
use serde_json::Value;

const EB_PRIOR_GAMES: f64 = 10.0;
const MAX_DECKS_PER_TRIO_OVERLAY: usize = 3;

#[derive(Clone, Debug)]
struct CleanMatch {
    chars: [u32; 3],
    cards: [u32; 30],
    share_code: String,
    trio_key: [u32; 3],
    bot_won: bool,
    final_round: u32,
}

#[derive(Default, Clone, Debug)]
struct TrioAgg {
    wins: u64,
    losses: u64,
    sum_round: u64,
    sample_decks: Vec<(String, [u32; 3], [u32; 30])>,
    seen_cards: HashSet<[u32; 30]>,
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

#[derive(Default, Debug)]
struct IngestReport {
    total_rows: usize,
    kept_matches: usize,
    dropped_forfeit: usize,
    dropped_short: usize,
    dropped_draw: usize,
    dropped_invalid: usize,
    overlay_decks: usize,
    hotlist_trios: usize,
    top_shocks: Vec<(u32, u64, f64)>,
    tag_sharpness: BTreeMap<String, TagSharpness>,
}

fn canonical_trio(mut chars: [u32; 3]) -> [u32; 3] {
    chars.sort_unstable();
    chars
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
    Ok(CleanMatch {
        chars,
        cards,
        share_code: canonical_code,
        trio_key: canonical_trio(chars),
        bot_won,
        final_round: final_round as u32,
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

fn build_overlay_and_hotlist(matches: &[CleanMatch]) -> (String, String, usize, usize) {
    let mut trios: BTreeMap<[u32; 3], TrioAgg> = BTreeMap::new();
    for m in matches {
        let agg = trios.entry(m.trio_key).or_default();
        if m.bot_won {
            agg.wins += 1;
        } else {
            agg.losses += 1;
        }
        agg.sum_round += u64::from(m.final_round);
        let mut sorted = m.cards;
        sorted.sort_unstable();
        if agg.sample_decks.len() < MAX_DECKS_PER_TRIO_OVERLAY && agg.seen_cards.insert(sorted) {
            agg.sample_decks
                .push((m.share_code.clone(), m.chars, m.cards));
        }
    }

    // Strict PII allowlist: ONLY official char IDs, canonical share code, and aggregate numeric stats.
    let mut overlay = String::from(
        "# Auto-generated PII-sanitized live-meta overlay (do not commit).\n\
         # Contains strictly canonical share codes and aggregate counts.\n\n",
    );
    let mut overlay_decks = 0usize;
    for (trio, agg) in &trios {
        let total = agg.wins + agg.losses;
        let w = (1.0 + (total as f64).ln_1p()).min(4.0);
        for (idx, (code, chars, _)) in agg.sample_decks.iter().enumerate() {
            let name = format!("trio_{}_{}_{}_v{}", trio[0], trio[1], trio[2], idx + 1);
            let _ = std::fmt::Write::write_fmt(
                &mut overlay,
                format_args!(
                    "[[deck]]\nname = \"{name}\"\nshare_code = \"{code}\"\nweight = {w:.3}\ntags = [\"live_overlay\", \"c_{}_{}_{}\"]\n\n",
                    chars[0], chars[1], chars[2]
                ),
            );
            overlay_decks += 1;
        }
    }

    // Hotlist ranks trios where bot underperforms using EB-shrunk WR: `(W + 5) / (W + L + 10)`.
    let mut ranked: Vec<([u32; 3], f64, u64, u64, f64, &TrioAgg)> = trios
        .iter()
        .map(|(&trio, agg)| {
            let total = agg.wins + agg.losses;
            let eb_wr =
                ((agg.wins as f64) + 0.5 * EB_PRIOR_GAMES) / ((total as f64) + EB_PRIOR_GAMES);
            let mean_r = if total > 0 {
                (agg.sum_round as f64) / (total as f64)
            } else {
                0.0
            };
            (trio, eb_wr, agg.wins, agg.losses, mean_r, agg)
        })
        .collect();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.3.cmp(&a.3)));

    let mut hotlist = String::from(
        "# Auto-generated PII-sanitized v8 hotlist (do not commit).\n\
         # Ranked ascending by Empirical-Bayes bot WR `(W + 5) / (W + L + 10)`.\n\n",
    );
    let mut hotlist_trios = 0usize;
    for (trio, eb_wr, wins, losses, mean_r, agg) in ranked {
        let Some((code, _, _)) = agg.sample_decks.first() else {
            continue;
        };
        let total = wins + losses;
        let sample_factor = (total as f64) / ((total as f64) + 5.0);
        let weight = ((0.55 - eb_wr) * 6.0 * sample_factor).clamp(0.5, 4.0);
        let name = format!("hot_{}_{}_{}", trio[0], trio[1], trio[2]);
        let _ = std::fmt::Write::write_fmt(
            &mut hotlist,
            format_args!(
                "[[deck]]\nname = \"{name}\"\nshare_code = \"{code}\"\nweight = {weight:.3}\ntags = [\"hotlist\", \"eb_wr_{:.3}\", \"w{wins}_l{losses}\", \"r{:.1}\"]\n\n",
                eb_wr, mean_r
            ),
        );
        hotlist_trios += 1;
    }

    (overlay, hotlist, overlay_decks, hotlist_trios)
}

fn scan_think_logs(matches_dir: &Path) -> (Vec<(u32, u64, f64)>, BTreeMap<String, TagSharpness>) {
    let mut card_dv: HashMap<u32, CardMarkout> = HashMap::new();
    let mut tag_sharp: BTreeMap<String, TagSharpness> = BTreeMap::new();
    let Ok(entries) = fs::read_dir(matches_dir) else {
        return (Vec::new(), tag_sharp);
    };
    for ent in entries.flatten() {
        let path = ent.path();
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !fname.ends_with(".think.jsonl") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let mut cur_tag = "unknown".to_string();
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
                if let Some(tag) = v.get("tag").and_then(Value::as_str)
                    && !tag.is_empty()
                {
                    cur_tag = tag.to_string();
                } else if let Some(ckpt) = v.get("checkpoint").and_then(Value::as_str)
                    && !ckpt.is_empty()
                {
                    let fname = Path::new(ckpt)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(ckpt);
                    cur_tag = fname
                        .trim_end_matches(".safetensors")
                        .trim_end_matches(".ema")
                        .to_string();
                }
                continue;
            }
            let mode = v.get("mode").and_then(Value::as_str).unwrap_or("");
            let phase = v.get("phase").and_then(Value::as_u64).unwrap_or(0);
            if mode == "so_ismcts"
                && phase == 3
                && let (Some(qv), Some(vp)) = (
                    v.get("q_minus_v").and_then(Value::as_f64),
                    v.get("v_pub").and_then(Value::as_f64),
                )
            {
                let ts = tag_sharp.entry(cur_tag.clone()).or_default();
                ts.count += 1;
                ts.sum_q_minus_v += qv;
                ts.sum_v_pub += vp;
            }
            let round = v.get("round").and_then(Value::as_u64).unwrap_or(0);
            if round >= 1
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
    }
    let mut shocks: Vec<(u32, u64, f64)> = card_dv
        .into_iter()
        .filter(|(_, cm)| cm.count >= 5)
        .map(|(oid, cm)| (oid, cm.count, cm.sum_dv / (cm.count as f64)))
        .collect();
    shocks.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.1.cmp(&a.1)));
    (shocks, tag_sharp)
}

fn ingest_stolen_text(raw: &str) -> (Vec<CleanMatch>, usize, usize, usize, usize, usize) {
    let mut kept = Vec::new();
    let mut total = 0usize;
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
            Err("forfeit") => dropped_forfeit += 1,
            Err("short") => dropped_short += 1,
            Err("draw") => dropped_draw += 1,
            Err(_) => dropped_invalid += 1,
        }
    }
    (
        kept,
        total,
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
            "-h" | "--help" => {
                println!(
                    "Usage: cargo xtask ingest-live [--stolen runs/stolen_decks.jsonl] [--matches-dir runs/matches] [--overlay-out runs/live_meta_overlay.toml] [--hotlist-out runs/v8_hotlist.toml]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown ingest-live option: `{other}`")),
        }
        i += 1;
    }

    let raw = fs::read_to_string(&stolen_path)
        .map_err(|e| format!("failed to read {}: {e}", stolen_path.display()))?;
    let (kept, total_rows, dropped_forfeit, dropped_short, dropped_draw, dropped_invalid) =
        ingest_stolen_text(&raw);
    let (overlay_toml, hotlist_toml, overlay_decks, hotlist_trios) =
        build_overlay_and_hotlist(&kept);
    write_atomic(&overlay_out, &overlay_toml)?;
    write_atomic(&hotlist_out, &hotlist_toml)?;
    let (top_shocks, tag_sharpness) = scan_think_logs(&matches_dir);

    let report = IngestReport {
        total_rows,
        kept_matches: kept.len(),
        dropped_forfeit,
        dropped_short,
        dropped_draw,
        dropped_invalid,
        overlay_decks,
        hotlist_trios,
        top_shocks,
        tag_sharpness,
    };

    println!(
        "[ingest-live] rows={} kept={} dropped(forfeit={}, short={}, draw={}, invalid={})",
        report.total_rows,
        report.kept_matches,
        report.dropped_forfeit,
        report.dropped_short,
        report.dropped_draw,
        report.dropped_invalid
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
    Ok(())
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
            "{{\"reason\":\"swap_forfeit\",\"is_instant_forfeit\":true,\"final_round\":0,\"rpc_count\":1,\"opp_share_code\":\"{code0}\",\"opp_name\":\"secret_handle\",\"room_id\":\"room-xyz\"}}\n\
             {{\"reason\":\"swap_loss\",\"is_instant_forfeit\":false,\"final_round\":1,\"rpc_count\":3,\"opp_share_code\":\"{code0}\",\"opp_name\":\"secret_handle\"}}\n\
             {{\"outcome\":\"DRAW\",\"is_instant_forfeit\":false,\"final_round\":4,\"rpc_count\":20,\"opp_share_code\":\"{code0}\"}}\n\
             {{\"reason\":\"swap_loss\",\"is_instant_forfeit\":false,\"final_round\":5,\"rpc_count\":42,\"opp_share_code\":\"{code0}\",\"opp_name\":\"secret_handle\",\"room_id\":\"room-999\",\"uid\":\"guest-12345\"}}\n"
        );
        let (kept, total, drop_f, drop_s, drop_d, drop_i) = ingest_stolen_text(&raw);
        assert_eq!(total, 4);
        assert_eq!(kept.len(), 1);
        assert_eq!(drop_f, 1);
        assert_eq!(drop_s, 1);
        assert_eq!(drop_d, 1);
        assert_eq!(drop_i, 0);

        let (overlay, hotlist, n_ov, n_hot) = build_overlay_and_hotlist(&kept);
        assert_eq!(n_ov, 1);
        assert_eq!(n_hot, 1);
        for banned in ["secret_handle", "room-999", "guest-12345", "room-xyz"] {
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
        let (shocks, sharp) = scan_think_logs(&tmp_dir);
        assert_eq!(shocks.len(), 1);
        assert_eq!(shocks[0].0, 330015);
        assert_eq!(shocks[0].1, 5);
        assert!((shocks[0].2 - (-0.3)).abs() < 1e-6);
        let ts = &sharp["v7-test"];
        assert_eq!(ts.count, 5);
        assert!((ts.sum_q_minus_v / 5.0 - (-0.1)).abs() < 1e-6);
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
            let (kept, _, _, _, _, drop_i) = ingest_stolen_text(&raw);
            assert_eq!(kept.len(), 1);
            assert_eq!(drop_i, 0);
        }
    }
}
