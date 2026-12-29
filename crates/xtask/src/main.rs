// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Workspace automation (`cargo xtask <cmd>`):
//   - check-decks    : validate decks/{meta,classic,community,focus_linnea,live_meta,cold_96,universal,universal_v6,v6_curriculum}.toml
//   - check-spdx     : verify AGPL-3.0-or-later SPDX headers across .rs/.ts/.py sources
//   - check-agents   : verify AGENTS.md exists and stays strictly < 20,000 bytes
//   - check-upstream : verify UPSTREAM.toml metadata, submodule HEAD, proto/ byte-parity, and generated_share_ids.rs
//   - regen-share-ids: regenerate crates/retaim-core/src/generated_share_ids.rs from vendor share_id.json
//   - verify         : run fmt, clippy (-D warnings), workspace tests, check-spdx, check-agents, codegen --check, check-upstream, check-decks
//   - sync           : print (or with --apply, run) the 1-command submodule + UPSTREAM.toml + proto sync

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

mod codegen;
mod ingest_live;
mod ladder;

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::{DeckPool, verify_deck, verify_deck_parts, verify_deck_strict};
use retaim_core::share_code::{contains_block_word, decode_share_code, encode_share_code};

const AGENTS_MD_MAX_BYTES: u64 = 20_000;
const SUB_AGENTS_MD_MAX_BYTES: u64 = 4_000;
const TOTAL_AGENTS_MD_MAX_BYTES: u64 = 36_000;
const META_LOG_MAX_LINES: usize = 100;
const COLD_96_EXPECTED_DECKS: usize = 96;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn print_usage() {
    eprintln!(
        "Usage: cargo xtask <command> [options]\n\n\
         Commands:\n  \
           check-decks              Validate decks/{{meta,classic,community,focus_linnea,live_meta,cold_96,universal,universal_v6,v6_curriculum}}.toml\n  \
           check-spdx               Verify AGPL-3.0-or-later SPDX headers across .rs/.ts/.py files\n  \
           check-agents             Verify AGENTS.md exists and stays strictly < 20,000 bytes\n  \
           codegen [--check]        Generate Rust/Python/TS schema & CLI tables from schema/model_spec.toml\n  \
           ladder [--ledger P]      Compute multi-anchor MLE Bradley-Terry Elo ladder + 95% CIs from runs/ledger.jsonl\n  \
           ingest-live [opts]       PII-sanitized KOTH overlay/hotlist ingest + card-conditional Delta-V Markout radar\n  \
           import-manifest <in> <out> Merge decks.zip curated JSON + v7.3 pools into a verified TOML pool\n  \
           check-upstream           Verify UPSTREAM.toml, submodule HEAD, proto/ byte-parity, and generated_share_ids.rs\n  \
           regen-share-ids          Regenerate crates/retaim-core/src/generated_share_ids.rs from UPSTREAM.toml commit\n  \
           verify                   Run fmt, clippy (-D warnings), cargo test --workspace, check-spdx, check-agents, codegen --check, check-upstream, check-decks\n  \
           update-sdk               Update pinned piovium/retaim-sdk git commits in both root and retaim-py Cargo.lock\n  \
           sync [--apply] [--rev R] Print (or apply) submodule + UPSTREAM.toml + proto/ sync workflow"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::FAILURE;
    };

    let root = workspace_root();
    let res = match cmd {
        "check-decks" => check_decks(&root),
        "check-spdx" => check_spdx(&root),
        "check-agents" => check_agents_md_size(&root),
        "codegen" => codegen::run_codegen(&root, &args[1..]),
        "ladder" => ladder::run_ladder(&root, &args[1..]),
        "ingest-live" => ingest_live::run_ingest_live(&root, &args[1..]),
        "import-manifest" => import_manifest(&root, &args[1..]),
        "check-upstream" => check_upstream(&root),
        "regen-share-ids" => regen_share_ids(&root),
        "verify" => run_verify(&root),
        "update-sdk" => run_update_sdk(&root),
        "sync" => run_sync(&root, &args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("unknown xtask command: `{other}`");
            print_usage();
            Err(format!("unknown command `{other}`"))
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[xtask] error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn extract_locked_sdk_sha(lock_path: &Path, pkg_name: &str) -> Result<String, String> {
    let text = fs::read_to_string(lock_path)
        .map_err(|e| format!("failed to read {}: {e}", lock_path.display()))?;
    let needle = format!("name = \"{pkg_name}\"");
    let mut in_pkg = false;
    for line in text.lines() {
        let t = line.trim();
        if t == "[[package]]" {
            in_pkg = false;
        } else if t == needle {
            in_pkg = true;
        } else if in_pkg
            && let Some(rest) = t.strip_prefix("source = \"")
            && rest.contains("github.com/piovium/retaim-sdk")
            && let Some((_, sha_part)) = rest.trim_end_matches('"').rsplit_once('#')
        {
            return Ok(sha_part.to_string());
        }
    }
    Err(format!(
        "could not locate pinned git SHA for `{pkg_name}` in {}",
        lock_path.display()
    ))
}

fn run_update_sdk(root: &Path) -> Result<(), String> {
    let commands: [&[&str]; 2] = [
        &["update", "-p", "retaim-sdk-core", "-p", "retaim-sdk-search"],
        &[
            "update",
            "--manifest-path",
            "crates/retaim-py/Cargo.toml",
            "-p",
            "retaim-sdk-core",
        ],
    ];
    for args in commands {
        println!("[update-sdk] $ cargo {}", args.join(" "));
        let status = Command::new("cargo")
            .current_dir(root)
            .args(args)
            .status()
            .map_err(|e| format!("failed to run cargo {}: {e}", args.join(" ")))?;
        if !status.success() {
            return Err(format!(
                "cargo {} failed with status {status}",
                args.join(" ")
            ));
        }
    }
    let root_sha = extract_locked_sdk_sha(&root.join("Cargo.lock"), "retaim-sdk-core")?;
    let py_sha =
        extract_locked_sdk_sha(&root.join("crates/retaim-py/Cargo.lock"), "retaim-sdk-core")?;
    if root_sha != py_sha {
        return Err(format!(
            "lockfile skew detected after update-sdk: root Cargo.lock={root_sha} vs crates/retaim-py/Cargo.lock={py_sha}"
        ));
    }
    println!(
        "[update-sdk] OK synced root Cargo.lock and crates/retaim-py/Cargo.lock to piovium/retaim-sdk#{root_sha}"
    );
    Ok(())
}

/// Validate every deck in `decks/{meta,classic,community,focus_linnea,live_meta,cold_96,universal,universal_v6,v6_curriculum}.toml`.
fn check_decks(root: &Path) -> Result<(), String> {
    let mut total_checked = 0usize;
    let mut univ_v6_pool: Option<DeckPool> = None;
    let mut cold_96_pool: Option<DeckPool> = None;
    let mut reference_trios: BTreeSet<[u32; 3]> = BTreeSet::new();
    let mut reference_decks: BTreeSet<([u32; 3], [u32; 30])> = BTreeSet::new();

    for rel in [
        "decks/meta.toml",
        "decks/classic.toml",
        "decks/community.toml",
        "decks/focus_linnea.toml",
        "decks/live_meta.toml",
        "decks/cold_96.toml",
        "decks/universal.toml",
        "decks/universal_v6.toml",
        "decks/v6_curriculum.toml",
    ] {
        let path = root.join(rel);
        let pool = DeckPool::from_file(&REGISTRY_V2, &path)?;
        let is_ref_pool = matches!(
            rel,
            "decks/meta.toml" | "decks/live_meta.toml" | "decks/v6_curriculum.toml"
        );
        let is_cold_96 = rel == "decks/cold_96.toml";
        for deck in &pool.decks {
            verify_deck(&REGISTRY_V2, deck)
                .map_err(|e| format!("{rel}: deck `{}` failed verify_deck: {e}", deck.name))?;
            if is_cold_96 {
                verify_deck_strict(&REGISTRY_V2, &deck.characters, &deck.cards).map_err(|e| {
                    format!("{rel}: deck `{}` failed verify_deck_strict: {e}", deck.name)
                })?;
            }
            let code = encode_share_code(&deck.characters, &deck.cards)
                .map_err(|e| format!("{rel}: deck `{}` share encode failed: {e}", deck.name))?;
            if contains_block_word(&code) {
                return Err(format!(
                    "{rel}: deck `{}` produced blocked share code `{code}`",
                    deck.name
                ));
            }
            let (chars, cards) = decode_share_code(&REGISTRY_V2, &code)
                .map_err(|e| format!("{rel}: deck `{}` share roundtrip failed: {e}", deck.name))?;
            if chars != deck.characters || cards != deck.cards {
                return Err(format!(
                    "{rel}: deck `{}` share code roundtrip mismatch",
                    deck.name
                ));
            }
            if is_ref_pool {
                let mut trio = deck.characters;
                trio.sort_unstable();
                let mut sorted_cards = deck.cards;
                sorted_cards.sort_unstable();
                reference_trios.insert(trio);
                reference_decks.insert((trio, sorted_cards));
            }
        }
        println!("[check-decks] OK {rel} ({} decks verified)", pool.len());
        total_checked += pool.len();
        if rel == "decks/universal_v6.toml" {
            univ_v6_pool = Some(pool);
        } else if is_cold_96 {
            cold_96_pool = Some(pool);
        }
    }

    if let Some(ref cold) = cold_96_pool {
        if cold.len() != COLD_96_EXPECTED_DECKS {
            return Err(format!(
                "decks/cold_96.toml must contain exactly {COLD_96_EXPECTED_DECKS} decks (found {})",
                cold.len()
            ));
        }
        let mut seen_trios: BTreeSet<[u32; 3]> = BTreeSet::new();
        for deck in &cold.decks {
            let mut trio = deck.characters;
            trio.sort_unstable();
            let mut sorted_cards = deck.cards;
            sorted_cards.sort_unstable();
            if !seen_trios.insert(trio) {
                return Err(format!(
                    "decks/cold_96.toml contains duplicate unordered trio {:?} (`{}`)",
                    trio, deck.name
                ));
            }
            if reference_trios.contains(&trio) || reference_decks.contains(&(trio, sorted_cards)) {
                return Err(format!(
                    "decks/cold_96.toml deck `{}` (trio {:?}) overlaps decks/{{meta,live_meta,v6_curriculum}}.toml; re-freeze cold_96 on patch bump",
                    deck.name, trio
                ));
            }
        }
        println!(
            "[check-decks] OK decks/cold_96.toml invariants (96 strict decks, 96 unique trios, 0 overlap with meta/live_meta/v6_curriculum)"
        );
    }

    println!("[check-decks] OK total {total_checked} TOML decks verified against REGISTRY_V2");
    if let Some(ref pool) = univ_v6_pool {
        ingest_live::print_coverage_alarm_for_pool(
            "decks/universal_v6.toml",
            pool,
            ingest_live::COVERAGE_MIN_SHARE,
        );
    }
    let overlay_p = root.join("runs/live_meta_overlay.toml");
    if overlay_p.is_file() {
        ingest_live::print_coverage_alarm(
            "runs/live_meta_overlay.toml",
            &overlay_p,
            ingest_live::COVERAGE_MIN_SHARE,
        );
    }
    Ok(())
}

/// Merge `decks/{meta,classic,community,focus_linnea}.toml` with a `sampling-manifest-curated.json`
/// snapshot into a single deduplicated, verified, anonymized, tier-weighted TOML deck pool.
fn import_manifest(root: &Path, args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err(
            "usage: cargo xtask import-manifest <curated_json_path> <out_toml_path>".into(),
        );
    }
    let in_path = PathBuf::from(&args[0]);
    let out_path = PathBuf::from(&args[1]);
    let raw_json = fs::read_to_string(&in_path)
        .map_err(|e| format!("failed to read {}: {e}", in_path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&raw_json).map_err(|e| format!("invalid JSON: {e}"))?;

    #[derive(Clone)]
    struct DeckRec {
        priority: u8, // higher wins on dedup: 4=v7.3 top, 3=S, 2=A, 1=comm/classic, 0=D
        tier_key: &'static str,
        name: String,
        share_code: String,
        raw_weight: f64,
        tags: Vec<String>,
        chars: [u32; 3],
        cards: [u32; 30],
    }

    let canon_key = |chars: &[u32; 3], cards: &[u32; 30]| -> ([u32; 3], [u32; 30]) {
        let mut sc = *chars;
        sc.sort_unstable();
        let mut sk = *cards;
        sk.sort_unstable();
        (sc, sk)
    };

    let mut by_key: BTreeMap<([u32; 3], [u32; 30]), DeckRec> = BTreeMap::new();
    let mut insert_rec = |rec: DeckRec| {
        let key = canon_key(&rec.chars, &rec.cards);
        match by_key.get_mut(&key) {
            Some(existing) if existing.priority >= rec.priority => {
                for t in rec.tags {
                    if !existing.tags.contains(&t) {
                        existing.tags.push(t);
                    }
                }
            }
            _ => {
                by_key.insert(key, rec);
            }
        }
    };

    // 1. Load existing v7.3 curated TOML pools
    for rel in [
        "decks/meta.toml",
        "decks/community.toml",
        "decks/focus_linnea.toml",
        "decks/classic.toml",
    ] {
        let p = root.join(rel);
        let pool = DeckPool::from_file(&REGISTRY_V2, &p)?;
        for d in pool.decks {
            let code = encode_share_code(&d.characters, &d.cards)
                .map_err(|e| format!("{rel}: share encode failed for `{}`: {e}", d.name))?;
            if contains_block_word(&code) {
                continue;
            }
            let is_top = rel == "decks/meta.toml"
                || rel == "decks/focus_linnea.toml"
                || d.tags.iter().any(|t| t == "yankui");
            let (priority, tier_key) = if is_top {
                (4, "v73_top")
            } else {
                (1, "v73_other")
            };
            insert_rec(DeckRec {
                priority,
                tier_key,
                name: d.name.replace('"', "'"),
                share_code: code,
                raw_weight: f64::from(d.weight.max(0.1)),
                tags: d.tags,
                chars: d.characters,
                cards: d.cards,
            });
        }
    }

    // 2. Load curated JSON combinations
    let combs = val
        .get("combinations")
        .and_then(serde_json::Value::as_array)
        .ok_or("curated JSON missing `combinations` array")?;
    let mut skipped_verify = 0usize;
    let mut skipped_block = 0usize;
    let mut accepted_json = 0usize;

    for comb in combs {
        let comb_id = comb
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unk");
        let tier = comb
            .get("tier")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("D");
        let sw = comb
            .get("sampling_weight")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let (priority, tier_key) = match tier {
            "S" => (3, "S"),
            "A" => (2, "A"),
            _ => (0, "D"),
        };
        let Some(decks) = comb.get("decks").and_then(serde_json::Value::as_array) else {
            continue;
        };
        let mut valid_in_comb = Vec::new();
        for d in decks {
            let Some(cs) = d.get("characters").and_then(serde_json::Value::as_array) else {
                skipped_verify += 1;
                continue;
            };
            let Some(ks) = d.get("cards").and_then(serde_json::Value::as_array) else {
                skipped_verify += 1;
                continue;
            };
            if cs.len() != 3 {
                skipped_verify += 1;
                continue;
            }
            let chars = [
                cs[0].as_u64().unwrap_or(0) as u32,
                cs[1].as_u64().unwrap_or(0) as u32,
                cs[2].as_u64().unwrap_or(0) as u32,
            ];
            let cards_vec: Vec<u32> = ks
                .iter()
                .filter_map(|x| x.as_u64().map(|v| v as u32))
                .collect();
            let Ok(cards): Result<[u32; 30], _> = cards_vec.try_into() else {
                skipped_verify += 1;
                continue;
            };
            if verify_deck_parts(&REGISTRY_V2, &chars, &cards).is_err() {
                skipped_verify += 1;
                continue;
            }
            let Ok(code) = encode_share_code(&chars, &cards) else {
                skipped_verify += 1;
                continue;
            };
            if contains_block_word(&code) {
                skipped_block += 1;
                continue;
            }
            valid_in_comb.push((chars, cards, code));
        }
        if valid_in_comb.is_empty() {
            continue;
        }
        let per_deck_w = (sw / (valid_in_comb.len() as f64)).max(1e-9);
        for (idx, (chars, cards, code)) in valid_in_comb.into_iter().enumerate() {
            accepted_json += 1;
            insert_rec(DeckRec {
                priority,
                tier_key,
                name: format!("{tier}:{comb_id}#{}", idx + 1),
                share_code: code,
                raw_weight: per_deck_w,
                tags: vec!["universal".to_string(), format!("tier-{tier}")],
                chars,
                cards,
            });
        }
    }

    // 3. Normalize tier probability mass (sums to ~10000.0, every deck >= 0.05)
    let tier_targets = [
        ("v73_top", 2500.0f64),
        ("S", 2500.0f64),
        ("A", 2500.0f64),
        ("v73_other", 1000.0f64),
        ("D", 1500.0f64),
    ];
    let mut tier_sums: BTreeMap<&'static str, f64> = BTreeMap::new();
    let mut tier_cnts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for rec in by_key.values() {
        *tier_sums.entry(rec.tier_key).or_insert(0.0) += rec.raw_weight;
        *tier_cnts.entry(rec.tier_key).or_insert(0) += 1;
    }

    let mut out_recs: Vec<(DeckRec, f64)> = Vec::with_capacity(by_key.len());
    for rec in by_key.into_values() {
        let target = tier_targets
            .iter()
            .find(|(k, _)| *k == rec.tier_key)
            .map_or(1000.0, |(_, t)| *t);
        let denom = tier_sums
            .get(rec.tier_key)
            .copied()
            .unwrap_or(1.0)
            .max(1e-12);
        let w = (rec.raw_weight / denom * target).max(0.05);
        out_recs.push((rec, w));
    }
    out_recs.sort_by(|a, b| {
        b.0.priority
            .cmp(&a.0.priority)
            .then_with(|| b.1.total_cmp(&a.1))
    });

    // 4. Coverage report + check any missing playable character
    let obtainable_chars: BTreeSet<u32> = REGISTRY_V2
        .characters
        .iter()
        .filter(|c| c.obtainable)
        .map(|c| c.official_id)
        .collect();
    let mut seen_chars = BTreeSet::new();
    let mut seen_cards = BTreeSet::new();
    for (rec, _) in &out_recs {
        for &c in &rec.chars {
            seen_chars.insert(c);
        }
        for &k in &rec.cards {
            seen_cards.insert(k);
        }
    }
    let missing_chars: Vec<u32> = obtainable_chars.difference(&seen_chars).copied().collect();

    let mut out = String::with_capacity(out_recs.len() * 180);
    out.push_str(
        "# Unified Universal Generalist Deck Pool (v7.3 Meta + Community + Curated Tiers S/A/D)\n",
    );
    out.push_str(
        "# Curated tiered S/A/D dataset provided by 橘远是真的 (@CherryC9H13N, Piovium).\n",
    );
    out.push_str(
        "# Anonymized share codes verified against REGISTRY_V2; no player IDs or raw logs.\n",
    );
    out.push_str("# Mass split: v7.3 top 25% | S 25% | A 25% | v7.3 other 10% | D 15%.\n\n");
    for (rec, w) in &out_recs {
        let tags_toml: Vec<String> = rec
            .tags
            .iter()
            .map(|t| format!("\"{}\"", t.replace('"', "")))
            .collect();
        out.push_str(&format!(
            "[[deck]]\nname = \"{}\"\nshare_code = \"{}\"\nweight = {:.4}\ntags = [{}]\n\n",
            rec.name,
            rec.share_code,
            w,
            tags_toml.join(", ")
        ));
    }
    fs::write(&out_path, out)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

    println!(
        "[import-manifest] wrote {} unique verified decks -> {}",
        out_recs.len(),
        out_path.display()
    );
    println!(
        "  json accepted={accepted_json} skipped_verify={skipped_verify} skipped_block={skipped_block}"
    );
    for (tk, _) in tier_targets {
        println!(
            "  tier {tk:9}: {} decks",
            tier_cnts.get(tk).copied().unwrap_or(0)
        );
    }
    println!(
        "  coverage: {}/{} obtainable chars (missing: {:?}), {} unique action cards",
        seen_chars.intersection(&obtainable_chars).count(),
        obtainable_chars.len(),
        missing_chars,
        seen_cards.len()
    );
    Ok(())
}

/// Parse top-level `key = "value"` string fields from `UPSTREAM.toml`.
fn parse_upstream_toml(content: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_string();
            let val = v.trim().trim_matches('"').to_string();
            map.insert(key, val);
        }
    }
    map
}

fn list_proto_files(dir: &Path) -> Result<BTreeSet<String>, String> {
    let mut set = BTreeSet::new();
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read proto dir {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|e| format!("read_dir entry error: {e}"))?
            .path();
        if path.extension().and_then(|s| s.to_str()) == Some("proto")
            && let Some(name) = path.file_name().and_then(|s| s.to_str())
        {
            set.insert(name.to_string());
        }
    }
    Ok(set)
}

/// Verify `UPSTREAM.toml`, submodule HEAD, and `proto/` byte-for-byte parity.
fn check_upstream(root: &Path) -> Result<(), String> {
    let upstream_path = root.join("UPSTREAM.toml");
    let content = fs::read_to_string(&upstream_path)
        .map_err(|e| format!("failed to read {}: {e}", upstream_path.display()))?;
    let fields = parse_upstream_toml(&content);

    for req in [
        "repo",
        "branch",
        "game_version",
        "commit",
        "short_commit",
        "commit_date",
        "commit_subject",
    ] {
        match fields.get(req) {
            Some(v) if !v.is_empty() => {}
            _ => return Err(format!("UPSTREAM.toml missing required field `{req}`")),
        }
    }

    let commit = &fields["commit"];
    let short_commit = &fields["short_commit"];
    let game_version = &fields["game_version"];

    if commit.len() != 40 || !commit.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "UPSTREAM.toml `commit` must be a 40-char hex SHA, got `{commit}`"
        ));
    }
    if short_commit.len() < 7 || !commit.starts_with(short_commit) {
        return Err(format!(
            "UPSTREAM.toml `short_commit` `{short_commit}` is not a prefix of `commit` `{commit}`"
        ));
    }
    if !game_version.starts_with('v') {
        return Err(format!(
            "UPSTREAM.toml `game_version` should start with `v`, got `{game_version}`"
        ));
    }

    let submodule_dir = root.join("vendor/genius-invokation");
    let local_proto_dir = root.join("proto");
    let vendor_proto_dir = submodule_dir.join("proto");

    if submodule_dir.join(".git").exists() {
        let out = Command::new("git")
            .args(["-C", &submodule_dir.to_string_lossy(), "rev-parse", "HEAD"])
            .output()
            .map_err(|e| format!("failed to run git rev-parse HEAD in submodule: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "git rev-parse HEAD in submodule failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let head = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if &head != commit {
            return Err(format!(
                "submodule HEAD `{head}` does not match UPSTREAM.toml commit `{commit}`"
            ));
        }
    } else {
        println!(
            "[check-upstream] WARN submodule {} not initialized; skipping git HEAD check",
            submodule_dir.display()
        );
    }

    let local_protos = list_proto_files(&local_proto_dir)?;
    if local_protos.is_empty() {
        return Err(format!(
            "no .proto files found in {}",
            local_proto_dir.display()
        ));
    }

    if vendor_proto_dir.is_dir() {
        let vendor_protos = list_proto_files(&vendor_proto_dir)?;
        if local_protos != vendor_protos {
            return Err(format!(
                "proto/ file set {local_protos:?} does not match vendor/genius-invokation/proto/ {vendor_protos:?}"
            ));
        }
        for name in &local_protos {
            let local_bytes = fs::read(local_proto_dir.join(name))
                .map_err(|e| format!("failed to read proto/{name}: {e}"))?;
            let vendor_bytes = fs::read(vendor_proto_dir.join(name))
                .map_err(|e| format!("failed to read vendor proto/{name}: {e}"))?;
            if local_bytes != vendor_bytes {
                return Err(format!(
                    "proto/{name} differs from vendor/genius-invokation/proto/{name}"
                ));
            }
        }
        println!(
            "[check-upstream] OK UPSTREAM.toml ({game_version} @ {short_commit}), submodule HEAD matched, {} .proto files byte-identical",
            local_protos.len()
        );
    } else {
        println!(
            "[check-upstream] OK UPSTREAM.toml ({game_version} @ {short_commit}); vendor/genius-invokation/proto not present"
        );
    }

    let share_ids_path = root.join("crates/retaim-core/src/generated_share_ids.rs");
    let share_ids_src = fs::read_to_string(&share_ids_path)
        .map_err(|e| format!("failed to read {}: {e}", share_ids_path.display()))?;
    let share_commit = parse_generated_share_commit(&share_ids_src).ok_or_else(|| {
        format!(
            "{} missing `// Upstream commit: <sha>` header",
            share_ids_path.display()
        )
    })?;
    if share_commit != commit.as_str() {
        return Err(format!(
            "generated_share_ids.rs commit `{share_commit}` does not match UPSTREAM.toml commit `{commit}` (run `cargo xtask regen-share-ids`)"
        ));
    }

    let share_json_path =
        root.join("vendor/genius-invokation/packages/assets-manager/src/data/share_id.json");
    if share_json_path.is_file() {
        let share_json = fs::read_to_string(&share_json_path)
            .map_err(|e| format!("failed to read {}: {e}", share_json_path.display()))?;
        let expected_share_ids = render_generated_share_ids_rs(&share_json, commit)?;
        if share_ids_src != expected_share_ids {
            return Err(
                "generated_share_ids.rs differs from freshly rendered vendor share_id.json (run `cargo xtask regen-share-ids`)"
                    .to_string(),
            );
        }
    }

    let meta_rs_path = root.join("crates/retaim-core/src/v2/generated/meta.rs");
    let meta_rs_src = fs::read_to_string(&meta_rs_path)
        .map_err(|e| format!("failed to read {}: {e}", meta_rs_path.display()))?;
    let meta_commit = parse_generated_meta_commit(&meta_rs_src).ok_or_else(|| {
        format!(
            "{} missing `pub const UPSTREAM_COMMIT: &str = \"<sha>\";`",
            meta_rs_path.display()
        )
    })?;
    if meta_commit != commit.as_str() {
        return Err(format!(
            "v2/generated/meta.rs UPSTREAM_COMMIT `{meta_commit}` does not match UPSTREAM.toml commit `{commit}` (run `cargo xtask sync --apply`)"
        ));
    }

    Ok(())
}

fn parse_generated_share_commit(src: &str) -> Option<&str> {
    src.lines()
        .find_map(|line| line.strip_prefix("// Upstream commit: ").map(str::trim))
}

fn parse_generated_meta_commit(src: &str) -> Option<&str> {
    src.lines().find_map(|line| {
        line.trim()
            .strip_prefix("pub const UPSTREAM_COMMIT: &str = \"")
            .and_then(|rest| rest.strip_suffix("\";"))
    })
}

fn render_generated_share_ids_rs(
    share_json: &str,
    upstream_commit: &str,
) -> Result<String, String> {
    let raw: BTreeMap<String, u32> = serde_json::from_str(share_json)
        .map_err(|e| format!("failed to parse share_id.json: {e}"))?;
    let mut pairs: Vec<(u16, u32)> = Vec::with_capacity(raw.len());
    for (k, official_id) in raw {
        let share_id: u16 = k
            .parse()
            .map_err(|e| format!("invalid share_id key `{k}`: {e}"))?;
        pairs.push((share_id, official_id));
    }
    pairs.sort_by_key(|&(s, _)| s);
    let mut by_official: Vec<(u32, u16)> = pairs.iter().map(|&(s, o)| (o, s)).collect();
    by_official.sort_by_key(|&(o, _)| o);

    let mut out = String::with_capacity(pairs.len() * 48 + 512);
    out.push_str(&format!(
        "// Copyright (C) 2026 Piovium Labs\n\
         // SPDX-License-Identifier: AGPL-3.0-or-later\n\
         //\n\
         // AUTO-GENERATED from `piovium/genius-invokation` `packages/assets-manager/src/data/share_id.json`.\n\
         // Upstream commit: {upstream_commit}\n\
         // Sorted lookup tables for O(log N) 68-char deck share code encoding/decoding.\n\n\
         use crate::types::OfficialId;\n\n\
         pub static SHARE_ID_TO_OFFICIAL: &[(u16, OfficialId)] = &[\n"
    ));
    for &(s, o) in &pairs {
        out.push_str(&format!("    ({s}, {o}),\n"));
    }
    out.push_str("];\n\npub static OFFICIAL_TO_SHARE_ID: &[(OfficialId, u16)] = &[\n");
    for &(o, s) in &by_official {
        out.push_str(&format!("    ({o}, {s}),\n"));
    }
    out.push_str(
        "];\n\n\
         /// Look up official card/character ID from an official 12-bit share ID.\n\
         #[inline]\n\
         pub fn share_id_to_official(share_id: u16) -> Option<OfficialId> {\n    \
             SHARE_ID_TO_OFFICIAL\n        \
                 .binary_search_by_key(&share_id, |&(s, _)| s)\n        \
                 .ok()\n        \
                 .map(|i| SHARE_ID_TO_OFFICIAL[i].1)\n\
         }\n\n\
         /// Look up official 12-bit share ID from an official card/character ID.\n\
         #[inline]\n\
         pub fn official_to_share_id(official_id: OfficialId) -> Option<u16> {\n    \
             OFFICIAL_TO_SHARE_ID\n        \
                 .binary_search_by_key(&official_id, |&(o, _)| o)\n        \
                 .ok()\n        \
                 .map(|i| OFFICIAL_TO_SHARE_ID[i].1)\n\
         }\n",
    );
    Ok(out)
}

fn write_share_ids_atomic(root: &Path, upstream_commit: &str) -> Result<(), String> {
    let share_json_path =
        root.join("vendor/genius-invokation/packages/assets-manager/src/data/share_id.json");
    let share_json = fs::read_to_string(&share_json_path)
        .map_err(|e| format!("failed to read {}: {e}", share_json_path.display()))?;
    let rendered = render_generated_share_ids_rs(&share_json, upstream_commit)?;
    let dst = root.join("crates/retaim-core/src/generated_share_ids.rs");
    let tmp = root.join("crates/retaim-core/src/generated_share_ids.rs.tmp");
    fs::write(&tmp, rendered).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, &dst).map_err(|e| {
        format!(
            "failed to rename {} -> {}: {e}",
            tmp.display(),
            dst.display()
        )
    })?;
    Ok(())
}

fn regen_share_ids(root: &Path) -> Result<(), String> {
    let upstream_path = root.join("UPSTREAM.toml");
    let content = fs::read_to_string(&upstream_path)
        .map_err(|e| format!("failed to read {}: {e}", upstream_path.display()))?;
    let fields = parse_upstream_toml(&content);
    let commit = fields
        .get("commit")
        .ok_or_else(|| "UPSTREAM.toml missing `commit`".to_string())?;
    write_share_ids_atomic(root, commit)?;
    println!("[regen-share-ids] OK updated generated_share_ids.rs to commit {commit}");
    Ok(())
}

fn run_step(root: &Path, program: &str, args: &[&str]) -> Result<(), String> {
    println!("[verify] $ {program} {}", args.join(" "));
    let status = Command::new(program)
        .current_dir(root)
        .args(args)
        .status()
        .map_err(|e| format!("failed to spawn `{program}`: {e}"))?;
    if !status.success() {
        return Err(format!(
            "command `{program} {}` exited with {status}",
            args.join(" ")
        ));
    }
    Ok(())
}

fn check_spdx(root: &Path) -> Result<(), String> {
    const MARKER: &str = "SPDX-License-Identifier: AGPL-3.0-or-later";
    let scan_roots = [
        root.join("crates"),
        root.join("ts/src"),
        root.join("train/retaim_train"),
        root.join("train/scripts"),
        root.join("train/tests"),
        root.join(".agents"),
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut checked = 0usize;

    fn visit_dir(
        root: &Path,
        dir: &Path,
        checked: &mut usize,
        missing: &mut Vec<String>,
    ) -> Result<(), String> {
        let entries =
            fs::read_dir(dir).map_err(|e| format!("failed to read dir {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
            let path = entry.path();
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if path.is_dir() {
                if matches!(
                    name_str.as_ref(),
                    "target" | "node_modules" | ".venv" | ".git"
                ) {
                    continue;
                }
                visit_dir(root, &path, checked, missing)?;
                continue;
            }
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if !matches!(ext, "rs" | "ts" | "py") {
                continue;
            }
            *checked += 1;
            let content = fs::read_to_string(&path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            let has_header = content.lines().take(5).any(|line| line.contains(MARKER));
            if !has_header {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                missing.push(rel);
            }
        }
        Ok(())
    }

    for scan_root in &scan_roots {
        if scan_root.is_dir() {
            visit_dir(root, scan_root, &mut checked, &mut missing)?;
        }
    }
    if !missing.is_empty() {
        missing.sort();
        return Err(format!(
            "missing `{MARKER}` in first 5 lines of {} file(s): {}",
            missing.len(),
            missing.join(", ")
        ));
    }
    println!("[check-spdx] OK checked {checked} .rs/.ts/.py files");
    Ok(())
}

fn check_agents_md_size_at(path: &Path, max_bytes: u64) -> Result<u64, String> {
    let meta = fs::metadata(path).map_err(|e| {
        format!(
            "failed to stat {} for AGENTS.md size check: {e}",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let len = meta.len();
    if len >= max_bytes {
        return Err(format!(
            "AGENTS.md is {len} bytes (must be strictly < {max_bytes} B so Antigravity <user_rules> never truncates it)"
        ));
    }
    Ok(len)
}

fn collect_sub_agents_md(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_str.as_ref(),
                "target" | "node_modules" | ".venv" | ".git"
            ) {
                continue;
            }
            collect_sub_agents_md(root, &path, out)?;
        } else if name_str == "AGENTS.md" && path != root.join("AGENTS.md") {
            out.push(path);
        }
    }
    Ok(())
}

fn check_meta_log_lines_at(path: &Path, max_lines: usize) -> Result<usize, String> {
    let content =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let lines = content.lines().count();
    if lines > max_lines {
        return Err(format!(
            "{} has {lines} lines (must be <= {max_lines})",
            path.display()
        ));
    }
    Ok(lines)
}

fn check_hooks_json_at(path: &Path) -> Result<(), String> {
    let content =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&content)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    if !val.is_object() {
        return Err(format!("{} root must be a JSON object", path.display()));
    }
    Ok(())
}

/// Fail-closed guard verifying root/subdir `AGENTS.md` size caps, `docs/META_LOG.md` line cap, and `.agents/hooks.json` validity.
fn check_agents_md_size(root: &Path) -> Result<(), String> {
    let root_len = check_agents_md_size_at(&root.join("AGENTS.md"), AGENTS_MD_MAX_BYTES)?;
    let mut total_bytes = root_len;
    let mut sub_files: Vec<PathBuf> = Vec::new();
    for top in ["crates", "train", "ts"] {
        let dir = root.join(top);
        if dir.is_dir() {
            collect_sub_agents_md(root, &dir, &mut sub_files)?;
        }
    }
    sub_files.sort();
    for path in &sub_files {
        let sub_len = check_agents_md_size_at(path, SUB_AGENTS_MD_MAX_BYTES)?;
        total_bytes += sub_len;
    }
    if total_bytes > TOTAL_AGENTS_MD_MAX_BYTES {
        return Err(format!(
            "aggregate AGENTS.md size is {total_bytes} bytes (must be <= {TOTAL_AGENTS_MD_MAX_BYTES} B)"
        ));
    }
    let meta_log = root.join("docs/META_LOG.md");
    let meta_lines = if meta_log.is_file() {
        Some(check_meta_log_lines_at(&meta_log, META_LOG_MAX_LINES)?)
    } else {
        None
    };
    let hooks_json = root.join(".agents/hooks.json");
    if hooks_json.is_file() {
        check_hooks_json_at(&hooks_json)?;
    }
    println!(
        "[check-agents] OK root={root_len}B (<{AGENTS_MD_MAX_BYTES}B), sub={} files, total={total_bytes}B (<={TOTAL_AGENTS_MD_MAX_BYTES}B), meta_log={} lines, hooks_json={}",
        sub_files.len(),
        meta_lines.map_or_else(|| "absent".to_string(), |n| n.to_string()),
        if hooks_json.is_file() { "ok" } else { "absent" }
    );
    Ok(())
}

/// Run the full verification suite: fmt, clippy (-D warnings), workspace tests, check-spdx, check-agents, codegen --check, check-upstream, check-decks.
fn run_verify(root: &Path) -> Result<(), String> {
    run_step(root, "cargo", &["fmt", "--all", "--", "--check"])?;
    run_step(
        root,
        "cargo",
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_step(root, "cargo", &["test", "--workspace"])?;
    check_spdx(root)?;
    check_agents_md_size(root)?;
    codegen::run_codegen(root, &["--check".to_string()])?;
    check_upstream(root)?;
    check_decks(root)?;
    println!("[verify] ALL CHECKS PASSED");
    Ok(())
}

/// Update `commit`, `short_commit`, `commit_date`, `commit_subject`, and `previous_commit` in `UPSTREAM.toml`.
fn render_updated_upstream_toml(
    original: &str,
    new_commit: &str,
    new_date: &str,
    new_subject: &str,
    prev_commit: &str,
) -> String {
    let short_commit = &new_commit[..new_commit.len().min(8)];
    let escaped_subject = new_subject.replace('\\', "\\\\").replace('"', "\\\"");
    let mut out = String::with_capacity(original.len() + 64);
    for line in original.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("commit =") {
            out.push_str(&format!("commit = \"{new_commit}\"\n"));
        } else if trimmed.starts_with("short_commit =") {
            out.push_str(&format!("short_commit = \"{short_commit}\"\n"));
        } else if trimmed.starts_with("commit_date =") {
            out.push_str(&format!("commit_date = \"{new_date}\"\n"));
        } else if trimmed.starts_with("commit_subject =") {
            out.push_str(&format!("commit_subject = \"{escaped_subject}\"\n"));
        } else if trimmed.starts_with("previous_commit =") {
            out.push_str(&format!("previous_commit = \"{prev_commit}\"\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Print or execute (`--apply`) the 1-command submodule + `UPSTREAM.toml` + `proto/` sync workflow.
fn run_sync(root: &Path, args: &[String]) -> Result<(), String> {
    let mut apply = false;
    let mut rev: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--apply" => apply = true,
            "--rev" => {
                i += 1;
                rev = Some(
                    args.get(i)
                        .ok_or_else(|| "--rev requires a revision argument".to_string())?
                        .clone(),
                );
            }
            other => return Err(format!("unknown sync option `{other}`")),
        }
        i += 1;
    }

    let upstream_path = root.join("UPSTREAM.toml");
    let original = fs::read_to_string(&upstream_path)
        .map_err(|e| format!("failed to read UPSTREAM.toml: {e}"))?;
    let fields = parse_upstream_toml(&original);
    let branch = fields.get("branch").map(String::as_str).unwrap_or("main");
    let target_rev = rev.unwrap_or_else(|| format!("origin/{branch}"));

    if !apply {
        println!(
            "# Dry-run: upstream sync + v2 AOT compiler regeneration (re-run with `cargo xtask sync --apply`)\n\
             git submodule update --init\n\
             git -C vendor/genius-invokation fetch origin {branch}\n\
             git -C vendor/genius-invokation checkout {target_rev}\n\
             pnpm --dir vendor/genius-invokation install --frozen-lockfile\n\
             pnpm --dir vendor/genius-invokation --filter @gi-tcg/core... --filter @gi-tcg/data... build\n\
             node ts/src/compiler/export_gts_ir.ts vendor/genius-invokation target/gts_ir.json\n\
             node ts/src/compiler/emit_registry.ts target/gts_ir.json vendor/genius-invokation target/v2_generated_staging target/vocab_registry.json.staging target/threat_buckets.json.staging\n\
             node ts/src/compiler/analyze_semantics.ts target/gts_ir.json target/gts_bus_tables_v7.bin target/v2_generated_staging/gts_bus.bin target/vocab_registry.json.staging\n\
             node ts/src/compiler/emit_gts_ir_tokens.ts target/gts_ir.json schema/gts_ir_vocab.toml target/v2_generated_staging/gts_ir_tokens.bin target/vocab_registry.json.staging target/v2_generated_staging/static_sem_v9.bin\n\
             # Swap staged generated files, vocab_registry.json, and threat_buckets.json atomically\n\
             cp vendor/genius-invokation/proto/*.proto proto/\n\
             # Update UPSTREAM.toml (commit, short_commit, commit_date, commit_subject, previous_commit)\n\
             # Regenerate crates/retaim-core/src/generated_share_ids.rs\n\
             cargo xtask check-upstream\n\
             cargo xtask check-decks"
        );
        return Ok(());
    }

    let submodule_dir = root.join("vendor/genius-invokation");
    let sub_str = submodule_dir.to_string_lossy().to_string();
    run_step(root, "git", &["submodule", "update", "--init"])?;
    run_step(root, "git", &["-C", &sub_str, "fetch", "origin", branch])?;
    run_step(root, "git", &["-C", &sub_str, "checkout", &target_rev])?;
    run_step(
        root,
        "pnpm",
        &[
            "--dir",
            "vendor/genius-invokation",
            "install",
            "--frozen-lockfile",
        ],
    )?;
    run_step(
        root,
        "pnpm",
        &[
            "--dir",
            "vendor/genius-invokation",
            "--filter",
            "@gi-tcg/core...",
            "--filter",
            "@gi-tcg/data...",
            "build",
        ],
    )?;

    let git_show = |fmt: &str| -> Result<String, String> {
        let out = Command::new("git")
            .args([
                "-C",
                &sub_str,
                "show",
                "-s",
                &format!("--format={fmt}"),
                "HEAD",
            ])
            .output()
            .map_err(|e| format!("git show failed: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "git show failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    };

    let new_commit = git_show("%H")?;
    let new_date = git_show("%cI")?;
    let new_subject = git_show("%s")?;
    let prev_commit = fields
        .get("commit")
        .cloned()
        .unwrap_or_else(|| new_commit.clone());

    // Regenerate v2 GTS-compiled Rust tables into a staging directory BEFORE mutating
    // `proto/`, `UPSTREAM.toml`, or `crates/retaim-core/src/v2/generated`.
    let ir_path = root.join("target/gts_ir.json");
    if let Some(parent) = ir_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let ir_str = ir_path.to_string_lossy().to_string();
    run_step(
        root,
        "node",
        &["ts/src/compiler/export_gts_ir.ts", &sub_str, &ir_str],
    )?;
    let staging_dir = root.join("target/v2_generated_staging");
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir)
            .map_err(|e| format!("failed to clear {}: {e}", staging_dir.display()))?;
    }
    fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("failed to create {}: {e}", staging_dir.display()))?;
    let vocab_path = root.join("vocab_registry.json");
    let vocab_staging_path = root.join("target/vocab_registry.json.staging");
    if vocab_staging_path.exists() {
        fs::remove_file(&vocab_staging_path)
            .map_err(|e| format!("failed to clear {}: {e}", vocab_staging_path.display()))?;
    }
    if vocab_path.exists() {
        fs::copy(&vocab_path, &vocab_staging_path).map_err(|e| {
            format!(
                "failed to stage {} -> {}: {e}",
                vocab_path.display(),
                vocab_staging_path.display()
            )
        })?;
    }
    let threat_buckets_path = root.join("schema/threat_buckets.json");
    let threat_buckets_staging_path = root.join("target/threat_buckets.json.staging");
    if threat_buckets_staging_path.exists() {
        fs::remove_file(&threat_buckets_staging_path).map_err(|e| {
            format!(
                "failed to clear {}: {e}",
                threat_buckets_staging_path.display()
            )
        })?;
    }
    if threat_buckets_path.exists() {
        fs::copy(&threat_buckets_path, &threat_buckets_staging_path).map_err(|e| {
            format!(
                "failed to stage {} -> {}: {e}",
                threat_buckets_path.display(),
                threat_buckets_staging_path.display()
            )
        })?;
    }
    let staging_str = staging_dir.to_string_lossy().to_string();
    let vocab_staging_str = vocab_staging_path.to_string_lossy().to_string();
    let tb_staging_str = threat_buckets_staging_path.to_string_lossy().to_string();
    run_step(
        root,
        "node",
        &[
            "ts/src/compiler/emit_registry.ts",
            &ir_str,
            &sub_str,
            &staging_str,
            &vocab_staging_str,
            &tb_staging_str,
        ],
    )?;
    let dense_bus_path = root.join("target/gts_bus_tables_v7.bin");
    let sparse_bus_path = staging_dir.join("gts_bus.bin");
    let dense_bus_str = dense_bus_path.to_string_lossy().to_string();
    let sparse_bus_str = sparse_bus_path.to_string_lossy().to_string();
    run_step(
        root,
        "node",
        &[
            "ts/src/compiler/analyze_semantics.ts",
            &ir_str,
            &dense_bus_str,
            &sparse_bus_str,
            &vocab_staging_str,
        ],
    )?;
    let grammar_path = root.join("schema/gts_ir_vocab.toml");
    let grammar_str = grammar_path.to_string_lossy().to_string();
    let staged_static_sem_path = staging_dir.join("static_sem_v9.bin");
    let staged_static_sem_str = staged_static_sem_path.to_string_lossy().to_string();
    let gts_ir_tokens_path = staging_dir.join("gts_ir_tokens.bin");
    let gts_ir_tokens_str = gts_ir_tokens_path.to_string_lossy().to_string();
    run_step(
        root,
        "node",
        &[
            "ts/src/compiler/emit_gts_ir_tokens.ts",
            &ir_str,
            &grammar_str,
            &gts_ir_tokens_str,
            &vocab_staging_str,
            &staged_static_sem_str,
        ],
    )?;
    for (label, path) in [
        ("registry.rs", staging_dir.join("registry.rs")),
        ("vocab.rs", staging_dir.join("vocab.rs")),
        ("static_sem.bin", staging_dir.join("static_sem.bin")),
        ("static_sem_v9.bin", staging_dir.join("static_sem_v9.bin")),
        ("static_sem_v10.bin", staging_dir.join("static_sem_v10.bin")),
        ("gts_bus.bin", sparse_bus_path),
        ("gts_bus_v9.bin", staging_dir.join("gts_bus_v9.bin")),
        ("gts_bus_v10.bin", staging_dir.join("gts_bus_v10.bin")),
        ("gts_ir_tokens.bin", gts_ir_tokens_path),
        ("vocab_registry.json", vocab_staging_path.clone()),
        ("threat_buckets.json", threat_buckets_staging_path.clone()),
    ] {
        let meta = fs::metadata(&path)
            .map_err(|e| format!("staged {label} missing at {}: {e}", path.display()))?;
        if meta.len() == 0 {
            return Err(format!("staged {label} is empty; aborting swap"));
        }
    }
    let generated_dir = root.join("crates/retaim-core/src/v2/generated");
    let backup_dir = root.join("target/v2_generated_backup");
    if backup_dir.exists() {
        fs::remove_dir_all(&backup_dir)
            .map_err(|e| format!("failed to clear {}: {e}", backup_dir.display()))?;
    }
    fs::rename(&generated_dir, &backup_dir).map_err(|e| {
        format!(
            "failed to move {} to backup {}: {e}",
            generated_dir.display(),
            backup_dir.display()
        )
    })?;
    if let Err(e) = fs::rename(&staging_dir, &generated_dir) {
        let _ = fs::rename(&backup_dir, &generated_dir);
        return Err(format!(
            "failed to swap staged generated dir into place: {e}"
        ));
    }
    let vocab_backup_path = root.join("target/vocab_registry.json.backup");
    if vocab_backup_path.exists() {
        fs::remove_file(&vocab_backup_path)
            .map_err(|e| format!("failed to clear {}: {e}", vocab_backup_path.display()))?;
    }
    let had_vocab_backup = if vocab_path.exists() {
        fs::copy(&vocab_path, &vocab_backup_path).map_err(|e| {
            format!(
                "failed to back up {} -> {}: {e}",
                vocab_path.display(),
                vocab_backup_path.display()
            )
        })?;
        true
    } else {
        false
    };
    if let Err(e) = fs::rename(&vocab_staging_path, &vocab_path) {
        let _ = fs::remove_dir_all(&generated_dir);
        let _ = fs::rename(&backup_dir, &generated_dir);
        if had_vocab_backup {
            let _ = fs::remove_file(&vocab_backup_path);
        }
        return Err(format!(
            "failed to swap staged vocab_registry.json into place: {e}"
        ));
    }
    if threat_buckets_staging_path.exists()
        && let Err(e) = fs::rename(&threat_buckets_staging_path, &threat_buckets_path)
    {
        if had_vocab_backup {
            let _ = fs::rename(&vocab_backup_path, &vocab_path);
        } else {
            let _ = fs::remove_file(&vocab_path);
        }
        let _ = fs::remove_dir_all(&generated_dir);
        let _ = fs::rename(&backup_dir, &generated_dir);
        return Err(format!(
            "failed to swap staged threat_buckets.json into place (rolled back): {e}"
        ));
    }
    let _ = fs::remove_file(&vocab_backup_path);
    let _ = fs::remove_dir_all(&backup_dir);

    let vendor_proto_dir = submodule_dir.join("proto");
    let local_proto_dir = root.join("proto");
    let vendor_protos = list_proto_files(&vendor_proto_dir)?;
    let local_protos = list_proto_files(&local_proto_dir)?;
    for name in &local_protos {
        if !vendor_protos.contains(name) {
            fs::remove_file(local_proto_dir.join(name))
                .map_err(|e| format!("failed to prune stale proto/{name}: {e}"))?;
        }
    }
    for name in &vendor_protos {
        fs::copy(vendor_proto_dir.join(name), local_proto_dir.join(name))
            .map_err(|e| format!("failed to copy proto/{name}: {e}"))?;
    }

    let updated = render_updated_upstream_toml(
        &original,
        &new_commit,
        &new_date,
        &new_subject,
        &prev_commit,
    );
    fs::write(&upstream_path, updated)
        .map_err(|e| format!("failed to write UPSTREAM.toml: {e}"))?;

    write_share_ids_atomic(root, &new_commit)?;

    // Run checks in fresh subprocesses so newly generated tables are compiled and verified.
    run_step(root, "cargo", &["xtask", "check-upstream"])?;
    run_step(root, "cargo", &["xtask", "check-decks"])?;
    println!("[sync] synced upstream to {new_commit} ({new_subject})");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "executed explicitly by `cargo xtask verify` and CI to avoid duplicate 23,788-deck checks"]
    fn workspace_decks_and_upstream_checks_pass() {
        let root = workspace_root();
        check_spdx(&root).expect("check-spdx must pass");
        check_agents_md_size(&root).expect("check-agents must pass");
        check_decks(&root).expect("check-decks must pass");
        check_upstream(&root).expect("check-upstream must pass");
    }

    #[test]
    fn check_agents_md_size_enforces_strict_20kb_limit() {
        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("retaim_xtask_agents_test_{pid}"));
        let ok_path = base.join("ok.md");
        let eq_path = base.join("eq.md");
        let missing_path = base.join("missing.md");
        fs::create_dir_all(&base).expect("create temp test dir");
        fs::write(&ok_path, vec![b'a'; (AGENTS_MD_MAX_BYTES - 1) as usize]).expect("write ok");
        fs::write(&eq_path, vec![b'a'; AGENTS_MD_MAX_BYTES as usize]).expect("write eq");

        assert_eq!(
            check_agents_md_size_at(&ok_path, AGENTS_MD_MAX_BYTES),
            Ok(AGENTS_MD_MAX_BYTES - 1)
        );
        assert!(check_agents_md_size_at(&eq_path, AGENTS_MD_MAX_BYTES).is_err());
        assert!(check_agents_md_size_at(&missing_path, AGENTS_MD_MAX_BYTES).is_err());
        assert!(check_agents_md_size_at(&base, AGENTS_MD_MAX_BYTES).is_err());
        assert!(check_agents_md_size(&workspace_root()).is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn check_sub_agents_meta_log_and_hooks_json_enforce_caps() {
        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("retaim_xtask_sub_agents_test_{pid}"));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("crates/sub")).expect("mkdir sub");
        fs::create_dir_all(base.join("docs")).expect("mkdir docs");
        fs::create_dir_all(base.join(".agents")).expect("mkdir .agents");

        fs::write(base.join("AGENTS.md"), b"# root\n").expect("write root");
        fs::write(
            base.join("crates/sub/AGENTS.md"),
            vec![b'a'; (SUB_AGENTS_MD_MAX_BYTES - 1) as usize],
        )
        .expect("write sub ok");
        fs::write(
            base.join("docs/META_LOG.md"),
            "line\n".repeat(META_LOG_MAX_LINES),
        )
        .expect("write meta ok");
        fs::write(base.join(".agents/hooks.json"), r#"{"g":{}}"#).expect("write hooks ok");
        assert!(check_agents_md_size(&base).is_ok());

        fs::write(
            base.join("crates/sub/AGENTS.md"),
            vec![b'a'; SUB_AGENTS_MD_MAX_BYTES as usize],
        )
        .expect("write sub big");
        assert!(check_agents_md_size(&base).is_err());

        fs::write(base.join("crates/sub/AGENTS.md"), b"# sub\n").expect("restore sub");
        fs::write(
            base.join("docs/META_LOG.md"),
            "line\n".repeat(META_LOG_MAX_LINES + 1),
        )
        .expect("write meta big");
        assert!(check_agents_md_size(&base).is_err());

        fs::write(base.join("docs/META_LOG.md"), "ok\n").expect("restore meta");
        fs::write(base.join(".agents/hooks.json"), "[]").expect("write bad hooks");
        assert!(check_agents_md_size(&base).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn render_updated_upstream_toml_rewrites_commit_metadata_cleanly() {
        let sample = "\
repo = \"https://github.com/piovium/genius-invokation\"
branch = \"main\"
game_version = \"v7.3.0\"
commit = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"
short_commit = \"aaaaaaaa\"
commit_date = \"2026-01-01T00:00:00+08:00\"
commit_subject = \"old\"
previous_commit = \"0000000000000000000000000000000000000000\"
";
        let updated = render_updated_upstream_toml(
            sample,
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "2026-12-18T12:00:00+08:00",
            "feat: \"quoted\" update",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        );
        let parsed = parse_upstream_toml(&updated);
        assert_eq!(parsed["commit"], "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        assert_eq!(parsed["short_commit"], "bbbbbbbb");
        assert_eq!(
            parsed["previous_commit"],
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        );
        assert_eq!(parsed["game_version"], "v7.3.0");
    }

    #[test]
    fn render_generated_share_ids_sorts_both_tables_and_embeds_commit() {
        let sample = r#"{"10": 1202, "1": 1101, "2": 1102}"#;
        let commit = "bdaeec6357be2bc0cb9c395fd3bb047ccaad1196";
        let rendered = render_generated_share_ids_rs(sample, commit).expect("render must succeed");
        assert_eq!(parse_generated_share_commit(&rendered), Some(commit));
        assert!(rendered.contains("    (1, 1101),\n    (2, 1102),\n    (10, 1202),"));
        assert!(rendered.contains("    (1101, 1),\n    (1102, 2),\n    (1202, 10),"));
    }
}
