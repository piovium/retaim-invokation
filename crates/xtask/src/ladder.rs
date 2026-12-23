// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Frozen multi-anchor MLE Bradley-Terry Elo ladder + paired-bootstrap 95% CIs
// over `runs/ledger.jsonl` (Wave E1 Research Factory).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

const ELO_SCALE: f64 = 400.0 / std::f64::consts::LN_10; // ~173.71779276130073

#[derive(Clone, Debug)]
struct MatchRecord {
    a: usize,
    b: usize,
    a_score: f64,
    games: f64,
}

#[derive(Clone, Debug, Default)]
struct PlayerStats {
    games: f64,
    score: f64,
    ms_sum: f64,
    ms_weight: f64,
}

#[derive(Clone, Debug)]
pub struct LadderRow {
    pub name: String,
    pub elo: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub games: u64,
    pub win_rate: f64,
    pub mean_ms: Option<f64>,
    pub anchored: bool,
    pub disconnected: bool,
}

/// Deterministic SplitMix64 RNG for reproducible bootstrap resampling.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Fit L2-regularized MLE Bradley-Terry strengths (`theta_i`, where `Elo_i = theta_i * ELO_SCALE`)
/// via damped Newton-coordinate ascent with optional frozen anchor strengths.
fn fit_bradley_terry(
    n_players: usize,
    records: &[MatchRecord],
    anchors: &BTreeMap<usize, f64>,
    reg_lambda: f64,
) -> Vec<f64> {
    let anchor_mean = if anchors.is_empty() {
        0.0
    } else {
        anchors.values().sum::<f64>() / (anchors.len() as f64 * ELO_SCALE)
    };
    let mut theta = vec![anchor_mean; n_players];
    for (&idx, &elo) in anchors {
        if idx < n_players {
            theta[idx] = elo / ELO_SCALE;
        }
    }

    // Aggregate pair totals for O(E) inner iterations.
    let mut pairs: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
    for r in records {
        if r.a == r.b || r.games <= 0.0 {
            continue;
        }
        let (lo, hi, sc_lo) = if r.a < r.b {
            (r.a, r.b, r.a_score)
        } else {
            (r.b, r.a, r.games - r.a_score)
        };
        let entry = pairs.entry((lo, hi)).or_insert((0.0, 0.0));
        entry.0 += sc_lo;
        entry.1 += r.games;
    }

    let mut grad = vec![0.0f64; n_players];
    let mut hess = vec![0.0f64; n_players];
    for _ in 0..200 {
        grad.fill(0.0);
        hess.fill(reg_lambda);
        for (&(i, j), &(s_i, n_ij)) in &pairs {
            let diff = (theta[i] - theta[j]).clamp(-20.0, 20.0);
            let p = 1.0 / (1.0 + (-diff).exp());
            let g = s_i - n_ij * p;
            let h = n_ij * p * (1.0 - p);
            grad[i] += g;
            grad[j] -= g;
            hess[i] += h;
            hess[j] += h;
        }
        let mut max_step = 0.0f64;
        for i in 0..n_players {
            if anchors.contains_key(&i) {
                continue;
            }
            let g_reg = grad[i] - reg_lambda * (theta[i] - anchor_mean);
            // Damping factor 0.5 guarantees contraction (spectral radius < 1) for simultaneous
            // Jacobi updates even on isolated 2-player components where both endpoints move.
            let step = (0.5 * g_reg / hess[i].max(1e-9)).clamp(-1.0, 1.0);
            theta[i] += step;
            max_step = max_step.max(step.abs());
        }
        if anchors.is_empty() && n_players > 0 {
            let mean = theta.iter().sum::<f64>() / n_players as f64;
            for t in &mut theta {
                *t -= mean;
            }
        }
        if max_step < 1e-9 {
            break;
        }
    }

    theta.into_iter().map(|t| t * ELO_SCALE).collect()
}

fn compute_connected(
    n_players: usize,
    records: &[MatchRecord],
    anchors: &BTreeMap<usize, f64>,
) -> Vec<bool> {
    if n_players == 0 {
        return Vec::new();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_players];
    for r in records {
        if r.a != r.b && r.games > 0.0 && r.a < n_players && r.b < n_players {
            adj[r.a].push(r.b);
            adj[r.b].push(r.a);
        }
    }
    let mut visited = vec![false; n_players];
    let mut stack: Vec<usize> = Vec::new();
    for &idx in anchors.keys() {
        if idx < n_players && !visited[idx] {
            visited[idx] = true;
            stack.push(idx);
        }
    }
    if stack.is_empty() {
        visited[0] = true;
        stack.push(0);
    }
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    visited
}

fn compute_ladder(
    names: &[String],
    records: &[MatchRecord],
    stats: &[PlayerStats],
    anchors: &BTreeMap<usize, f64>,
    bootstraps: usize,
) -> Vec<LadderRow> {
    let n = names.len();
    let reg_lambda = 1e-4;
    let point = fit_bradley_terry(n, records, anchors, reg_lambda);
    let connected = compute_connected(n, records, anchors);

    let mut boot_samples: Vec<Vec<f64>> = vec![Vec::with_capacity(bootstraps); n];
    if !records.is_empty() && bootstraps > 0 {
        let mut rng = SplitMix64(0x5245_5441_494d_7637);
        let mut resampled = Vec::with_capacity(records.len());
        for _ in 0..bootstraps {
            resampled.clear();
            for _ in 0..records.len() {
                resampled.push(records[rng.next_usize(records.len())].clone());
            }
            let est = fit_bradley_terry(n, &resampled, anchors, reg_lambda);
            for (i, &val) in est.iter().enumerate() {
                boot_samples[i].push(val);
            }
        }
    }

    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let (ci_lo, ci_hi) = if boot_samples[i].is_empty() {
            (point[i], point[i])
        } else {
            let s = &mut boot_samples[i];
            s.sort_by(f64::total_cmp);
            let lo_idx = ((s.len() as f64) * 0.025).floor() as usize;
            let hi_idx = (((s.len() as f64) * 0.975).ceil() as usize).min(s.len() - 1);
            (s[lo_idx], s[hi_idx])
        };
        let st = &stats[i];
        let win_rate = if st.games > 0.0 {
            st.score / st.games
        } else {
            0.5
        };
        let mean_ms = if st.ms_weight > 0.0 {
            Some(st.ms_sum / st.ms_weight)
        } else {
            None
        };
        rows.push(LadderRow {
            name: names[i].clone(),
            elo: point[i],
            ci_lo,
            ci_hi,
            games: st.games.round() as u64,
            win_rate,
            mean_ms,
            anchored: anchors.contains_key(&i),
            disconnected: !connected[i],
        });
    }
    rows.sort_by(|a, b| b.elo.total_cmp(&a.elo).then_with(|| a.name.cmp(&b.name)));
    rows
}

pub fn run_ladder(root: &Path, args: &[String]) -> Result<(), String> {
    let mut ledger_path = root.join("runs/ledger.jsonl");
    let mut raw_anchors: Vec<(String, f64)> = Vec::new();
    let mut bootstraps = 400usize;
    let mut pool_filter: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ledger" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or_else(|| "--ledger requires a path".to_string())?;
                ledger_path = PathBuf::from(p);
            }
            "--anchor" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or_else(|| "--anchor requires <label>=<elo>".to_string())?;
                let (k, v) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("invalid --anchor `{spec}` (expected label=elo)"))?;
                let elo: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid anchor Elo `{v}` in `{spec}`"))?;
                raw_anchors.push((k.to_string(), elo));
            }
            "--bootstraps" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--bootstraps requires an integer".to_string())?;
                bootstraps = v
                    .parse()
                    .map_err(|_| format!("invalid --bootstraps `{v}`"))?;
            }
            "--pool" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or_else(|| "--pool requires a deck pool substring".to_string())?;
                pool_filter = Some(p.to_string());
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cargo xtask ladder [--ledger runs/ledger.jsonl] [--pool <substr>] [--anchor <label>=<elo>]... [--bootstraps 400]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown ladder option: `{other}`")),
        }
        i += 1;
    }

    if !ledger_path.exists() {
        println!(
            "[ladder] ledger not found at {} (run `retaim-ai arena` to record matches).",
            ledger_path.display()
        );
        return Ok(());
    }

    let raw = fs::read_to_string(&ledger_path)
        .map_err(|e| format!("failed to read {}: {e}", ledger_path.display()))?;
    let pool_entries =
        parse_stratified_ledger_records(&raw, pool_filter.as_deref()).map_err(|(line_no, e)| {
            format!("{}:{}: invalid JSON: {e}", ledger_path.display(), line_no)
        })?;

    if pool_entries.is_empty() {
        println!(
            "[ladder] no compatible symmetric arena records found in {}.",
            ledger_path.display()
        );
        return Ok(());
    }

    // Validate that every user-provided `--anchor` matches at least one matching pool.
    for (label, _) in &raw_anchors {
        let matched = pool_entries
            .values()
            .any(|pd| pd.id_map.contains_key(label));
        if !matched {
            return Err(format!(
                "--anchor label `{label}` not found in any matching pool"
            ));
        }
    }

    for (pool_name, pool_data) in pool_entries {
        let mut anchors: BTreeMap<usize, f64> = BTreeMap::new();
        for (label, elo) in &raw_anchors {
            if let Some(&idx) = pool_data.id_map.get(label) {
                anchors.insert(idx, *elo);
            }
        }
        if anchors.is_empty() {
            if !raw_anchors.is_empty() {
                println!(
                    "\n[ladder] note: pool={pool_name} has no matching --anchor; anchoring top-games entry at 0.0"
                );
            }
            let top_idx = pool_data
                .stats
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.games.total_cmp(&b.games))
                .map_or(0, |(idx, _)| idx);
            anchors.insert(top_idx, 0.0);
        }

        let rows = compute_ladder(
            &pool_data.names,
            &pool_data.records,
            &pool_data.stats,
            &anchors,
            bootstraps,
        );
        println!(
            "\n[ladder] pool={pool_name} | {} entries across {} arena series ({} total games, {} bootstraps):",
            rows.len(),
            pool_data.records.len(),
            pool_data
                .records
                .iter()
                .map(|r| r.games)
                .sum::<f64>()
                .round() as u64,
            bootstraps
        );
        println!(
            "| {:<44} | {:>8} | {:>17} | {:>6} | {:>6} | {:>8} |",
            "Model / Config", "Elo", "95% CI", "Games", "WR%", "ms/mv"
        );
        println!(
            "|{:-<46}|{:-<10}|{:-<19}|{:-<8}|{:-<8}|{:-<10}|",
            "", "", "", "", "", ""
        );
        for r in &rows {
            let anchor_tag = if r.anchored { "*" } else { "" };
            let disc_tag = if r.disconnected {
                " [disconnected]"
            } else {
                ""
            };
            let display_name = format!("{}{disc_tag}", r.name);
            let elo_s = format!("{:+.1}{anchor_tag}", r.elo);
            let ci_s = format!("[{:+.1}, {:+.1}]", r.ci_lo, r.ci_hi);
            let ms_s = r
                .mean_ms
                .map_or_else(|| "-".to_string(), |m| format!("{m:.1}"));
            println!(
                "| {:<44} | {:>8} | {:>17} | {:>6} | {:>5.1}% | {:>8} |",
                display_name,
                elo_s,
                ci_s,
                r.games,
                r.win_rate * 100.0,
                ms_s
            );
        }
    }
    Ok(())
}

struct PoolLedgerData {
    id_map: BTreeMap<String, usize>,
    names: Vec<String>,
    stats: Vec<PlayerStats>,
    records: Vec<MatchRecord>,
}

fn parse_stratified_ledger_records(
    raw: &str,
    pool_filter: Option<&str>,
) -> Result<BTreeMap<String, PoolLedgerData>, (usize, serde_json::Error)> {
    let mut pools: BTreeMap<String, PoolLedgerData> = BTreeMap::new();

    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(trimmed).map_err(|e| (line_no + 1, e))?;
        if v.get("kind").and_then(Value::as_str) != Some("arena") {
            continue;
        }
        if v.get("provenance")
            .and_then(|p| p.get("asymmetric_decks"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let pool_name = v
            .get("provenance")
            .and_then(|p| p.get("decks"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        if let Some(filter) = pool_filter
            && !pool_name.contains(filter)
        {
            continue;
        }
        let Some(side_a_raw) = v.get("side_a").and_then(Value::as_str) else {
            continue;
        };
        let Some(side_b_raw) = v.get("side_b").and_then(Value::as_str) else {
            continue;
        };
        let ckpt_stem = |key: &str| -> Option<String> {
            let p = v.get("provenance")?.get(key)?.as_str()?;
            let fname = Path::new(p).file_name()?.to_str()?;
            Some(fname.trim_end_matches(".safetensors").to_string())
        };
        let side_a = match ckpt_stem("ckpt_a") {
            Some(stem) if !stem.is_empty() => format!("{stem} | {side_a_raw}"),
            _ => side_a_raw.to_string(),
        };
        let side_b = match ckpt_stem("ckpt_b") {
            Some(stem) if !stem.is_empty() => format!("{stem} | {side_b_raw}"),
            _ => side_b_raw.to_string(),
        };
        let a_wins = v.get("a_wins").and_then(Value::as_f64).unwrap_or(0.0);
        let a_losses = v.get("a_losses").and_then(Value::as_f64).unwrap_or(0.0);
        let draws = v.get("draws").and_then(Value::as_f64).unwrap_or(0.0);
        let games = a_wins + a_losses + draws;
        if games <= 0.0 {
            continue;
        }
        let a_score = a_wins + 0.5 * draws;
        let b_score = a_losses + 0.5 * draws;
        let pdata = pools
            .entry(pool_name.to_string())
            .or_insert_with(|| PoolLedgerData {
                id_map: BTreeMap::new(),
                names: Vec::new(),
                stats: Vec::new(),
                records: Vec::new(),
            });
        let intern = |label: &str, data: &mut PoolLedgerData| -> usize {
            if let Some(&id) = data.id_map.get(label) {
                return id;
            }
            let id = data.names.len();
            data.id_map.insert(label.to_string(), id);
            data.names.push(label.to_string());
            data.stats.push(PlayerStats::default());
            id
        };
        let a = intern(&side_a, pdata);
        let b = intern(&side_b, pdata);
        pdata.stats[a].games += games;
        pdata.stats[a].score += a_score;
        pdata.stats[b].games += games;
        pdata.stats[b].score += b_score;
        if let Some(ms_a) = v.get("mean_ms_per_move_a").and_then(Value::as_f64) {
            pdata.stats[a].ms_sum += ms_a * games;
            pdata.stats[a].ms_weight += games;
        }
        if let Some(ms_b) = v.get("mean_ms_per_move_b").and_then(Value::as_f64) {
            pdata.stats[b].ms_sum += ms_b * games;
            pdata.stats[b].ms_weight += games;
        }
        pdata.records.push(MatchRecord {
            a,
            b,
            a_score,
            games,
        });
    }
    Ok(pools)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bradley_terry_recovers_exact_elo_and_anchor_pinning() {
        let names = vec![
            "anchor".to_string(),
            "strong".to_string(),
            "weak".to_string(),
        ];
        // True Elos: anchor=0, strong=+100, weak=-100
        let p_sa = 1.0 / (1.0 + 10.0f64.powf(-100.0 / 400.0));
        let p_aw = p_sa;
        let p_sw = 1.0 / (1.0 + 10.0f64.powf(-200.0 / 400.0));
        let records = vec![
            MatchRecord {
                a: 1,
                b: 0,
                a_score: 100.0 * p_sa,
                games: 100.0,
            },
            MatchRecord {
                a: 0,
                b: 2,
                a_score: 100.0 * p_aw,
                games: 100.0,
            },
            MatchRecord {
                a: 1,
                b: 2,
                a_score: 100.0 * p_sw,
                games: 100.0,
            },
        ];
        let stats = vec![
            PlayerStats {
                games: 200.0,
                score: 100.0,
                ..Default::default()
            },
            PlayerStats {
                games: 200.0,
                score: 100.0 * (p_sa + p_sw),
                ..Default::default()
            },
            PlayerStats {
                games: 200.0,
                score: 100.0 * ((1.0 - p_aw) + (1.0 - p_sw)),
                ..Default::default()
            },
        ];
        let mut anchors = BTreeMap::new();
        anchors.insert(0, 0.0);
        let rows = compute_ladder(&names, &records, &stats, &anchors, 100);
        assert_eq!(rows[0].name, "strong");
        assert_eq!(rows[1].name, "anchor");
        assert_eq!(rows[2].name, "weak");
        assert!((rows[0].elo - 100.0).abs() < 0.2, "got {}", rows[0].elo);
        assert!(rows[1].elo.abs() < 1e-6);
        assert!((rows[2].elo + 100.0).abs() < 0.2, "got {}", rows[2].elo);
        assert!(rows[0].ci_lo <= rows[0].elo && rows[0].elo <= rows[0].ci_hi);
    }

    #[test]
    fn bradley_terry_converges_monotonically_on_isolated_pair() {
        let names = vec!["weak".to_string(), "strong".to_string()];
        let records = vec![MatchRecord {
            a: 0,
            b: 1,
            a_score: 31.0,
            games: 128.0,
        }];
        let stats = vec![
            PlayerStats {
                games: 128.0,
                score: 31.0,
                ..Default::default()
            },
            PlayerStats {
                games: 128.0,
                score: 97.0,
                ..Default::default()
            },
        ];
        let rows = compute_ladder(&names, &records, &stats, &BTreeMap::new(), 0);
        assert_eq!(rows[0].name, "strong");
        assert_eq!(rows[1].name, "weak");
        let gap = rows[0].elo - rows[1].elo;
        assert!(
            (gap - 198.16).abs() < 0.5,
            "expected exact ~198.2 Elo gap for 97-31, got {gap:.2}"
        );
    }

    #[test]
    fn ledger_parser_stratifies_by_deck_pool_and_skips_asymmetric() {
        let sample = r#"{"kind":"arena","provenance":{"decks":"meta","ckpt_a":"a.safetensors","ckpt_b":"b.safetensors"},"side_a":"s","side_b":"s","a_wins":30,"a_losses":20,"draws":0}
{"kind":"arena","provenance":{"decks":"community","ckpt_a":"a.safetensors","ckpt_b":"b.safetensors"},"side_a":"s","side_b":"s","a_wins":10,"a_losses":40,"draws":0}
{"kind":"arena","provenance":{"decks":"meta","asymmetric_decks":true,"ckpt_a":"a.safetensors","ckpt_b":"b.safetensors"},"side_a":"s","side_b":"s","a_wins":50,"a_losses":0,"draws":0}
"#;
        let pools = parse_stratified_ledger_records(sample, None).expect("parse");
        assert_eq!(pools.len(), 2);
        assert_eq!(pools["meta"].records.len(), 1);
        assert!((pools["meta"].records[0].games - 50.0).abs() < 1e-6);
        assert_eq!(pools["community"].records.len(), 1);
        assert!((pools["community"].records[0].a_score - 10.0).abs() < 1e-6);
        let filtered = parse_stratified_ledger_records(sample, Some("meta")).expect("filter");
        assert_eq!(filtered.len(), 1);
    }

    #[test]
    fn disconnected_component_centers_near_anchor_mean_and_is_flagged() {
        let names = vec![
            "anchor".to_string(),
            "iso_a".to_string(),
            "iso_b".to_string(),
        ];
        let records = vec![MatchRecord {
            a: 1,
            b: 2,
            a_score: 50.0,
            games: 100.0,
        }];
        let stats = vec![
            PlayerStats::default(),
            PlayerStats {
                games: 100.0,
                score: 50.0,
                ..Default::default()
            },
            PlayerStats {
                games: 100.0,
                score: 50.0,
                ..Default::default()
            },
        ];
        let mut anchors = BTreeMap::new();
        anchors.insert(0, 1000.0);
        let rows = compute_ladder(&names, &records, &stats, &anchors, 0);
        for r in &rows {
            if r.name == "anchor" {
                assert!(!r.disconnected);
                assert!((r.elo - 1000.0).abs() < 1e-6);
            } else {
                assert!(r.disconnected, "{} must be flagged disconnected", r.name);
                assert!(
                    (r.elo - 1000.0).abs() < 1.0,
                    "disconnected {} must stay near anchor_mean=1000, got {}",
                    r.name,
                    r.elo
                );
            }
        }
    }

    #[test]
    fn unmatched_user_anchor_returns_error() {
        let tmp =
            std::env::temp_dir().join(format!("retaim_ladder_test_{}.jsonl", std::process::id()));
        let sample = r#"{"kind":"arena","provenance":{"decks":"meta","ckpt_a":"a.safetensors","ckpt_b":"b.safetensors"},"side_a":"s","side_b":"s","a_wins":10,"a_losses":10,"draws":0}
"#;
        fs::write(&tmp, sample).expect("write");
        let args = vec![
            "--ledger".to_string(),
            tmp.to_string_lossy().to_string(),
            "--anchor".to_string(),
            "nonexistent=1000".to_string(),
        ];
        let err = run_ladder(Path::new("."), &args).expect_err("must reject unmatched anchor");
        assert!(err.contains("nonexistent"), "unexpected error: {err}");
        let _ = fs::remove_file(&tmp);
    }
}
