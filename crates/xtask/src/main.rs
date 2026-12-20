// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Workspace automation (`cargo xtask <cmd>`):
//   - check-decks    : validate decks/{meta,classic,community,focus_linnea}.toml and static META_DECKS
//   - check-upstream : verify UPSTREAM.toml metadata, submodule HEAD, proto/ byte-parity, and generated_share_ids.rs
//   - regen-share-ids: regenerate crates/retaim-core/src/generated_share_ids.rs from vendor share_id.json
//   - verify         : run fmt, clippy (-D warnings), workspace tests, check-upstream, check-decks
//   - sync           : print (or with --apply, run) the 1-command submodule + UPSTREAM.toml + proto sync

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::{DeckPool, verify_deck};
use retaim_core::share_code::{contains_block_word, decode_share_code, encode_share_code};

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
           check-decks              Validate decks/{{meta,classic,community,focus_linnea}}.toml via verify_deck\n  \
           check-upstream           Verify UPSTREAM.toml, submodule HEAD, proto/ byte-parity, and generated_share_ids.rs\n  \
           regen-share-ids          Regenerate crates/retaim-core/src/generated_share_ids.rs from UPSTREAM.toml commit\n  \
           verify                   Run fmt, clippy (-D warnings), cargo test --workspace, check-upstream, check-decks\n  \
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
        "check-upstream" => check_upstream(&root),
        "regen-share-ids" => regen_share_ids(&root),
        "verify" => run_verify(&root),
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

/// Validate every deck in `decks/{meta,classic,community,focus_linnea}.toml`.
fn check_decks(root: &Path) -> Result<(), String> {
    let mut total_checked = 0usize;

    for rel in [
        "decks/meta.toml",
        "decks/classic.toml",
        "decks/community.toml",
        "decks/focus_linnea.toml",
    ] {
        let path = root.join(rel);
        let pool = DeckPool::from_file(&REGISTRY_V2, &path)?;
        for deck in &pool.decks {
            verify_deck(&REGISTRY_V2, deck)
                .map_err(|e| format!("{rel}: deck `{}` failed verify_deck: {e}", deck.name))?;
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
        }
        println!("[check-decks] OK {rel} ({} decks verified)", pool.len());
        total_checked += pool.len();
    }

    println!("[check-decks] OK total {total_checked} TOML decks verified against REGISTRY_V2");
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

    Ok(())
}

fn parse_generated_share_commit(src: &str) -> Option<&str> {
    src.lines()
        .find_map(|line| line.strip_prefix("// Upstream commit: ").map(str::trim))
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

/// Run the full verification suite: fmt, clippy (-D warnings), workspace tests, check-upstream, check-decks.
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
             cp vendor/genius-invokation/proto/*.proto proto/\n\
             # Update UPSTREAM.toml (commit, short_commit, commit_date, commit_subject, previous_commit)\n\
             node ts/src/compiler/export_gts_ir.ts vendor/genius-invokation target/gts_ir.json\n\
             node ts/src/compiler/emit_registry.ts target/gts_ir.json vendor/genius-invokation crates/retaim-core/src/v2/generated vocab_registry.json\n\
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

    // Regenerate v2 GTS-compiled Rust tables into a staging directory before swapping atomically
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
    let staging_str = staging_dir.to_string_lossy().to_string();
    let vocab_staging_str = vocab_staging_path.to_string_lossy().to_string();
    run_step(
        root,
        "node",
        &[
            "ts/src/compiler/emit_registry.ts",
            &ir_str,
            &sub_str,
            &staging_str,
            &vocab_staging_str,
        ],
    )?;
    for (label, path) in [
        ("registry.rs", staging_dir.join("registry.rs")),
        ("vocab.rs", staging_dir.join("vocab.rs")),
        ("vocab_registry.json", vocab_staging_path.clone()),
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
    if let Err(e) = fs::rename(&vocab_staging_path, &vocab_path) {
        let _ = fs::remove_dir_all(&generated_dir);
        let _ = fs::rename(&backup_dir, &generated_dir);
        return Err(format!(
            "failed to swap staged vocab_registry.json into place: {e}"
        ));
    }
    let _ = fs::remove_dir_all(&backup_dir);

    write_share_ids_atomic(root, &new_commit)?;

    check_upstream(root)?;
    check_decks(root)?;
    println!("[sync] synced upstream to {new_commit} ({new_subject})");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_decks_and_upstream_checks_pass() {
        let root = workspace_root();
        check_decks(&root).expect("check-decks must pass");
        check_upstream(&root).expect("check-upstream must pass");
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
