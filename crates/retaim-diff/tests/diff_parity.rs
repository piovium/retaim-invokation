// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Integrated differential fuzz & oracle parity test suite against the pinned
// `vendor/genius-invokation` git submodule (`@gi-tcg/core` + `@gi-tcg/data`).
//
// Marked `#[ignore]` so `cargo test --workspace` stays fast and pure-Rust without Node.js.
// Run locally or in CI after building the submodule with:
//   cargo test --release -p retaim-diff -- --ignored --nocapture

use std::path::PathBuf;
use std::process::Command;

fn resolve_gi_repo() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let has_built_dists = |base: &PathBuf| {
        base.join("packages/core/dist").exists()
            && base.join("packages/data/dist").exists()
            && base.join("packages/typings/dist").exists()
    };
    let submodule = root.join("vendor/genius-invokation");
    if has_built_dists(&submodule) {
        return submodule;
    }
    let sibling = root.join("../genius-invokation");
    if has_built_dists(&sibling) {
        return sibling;
    }
    panic!(
        "Built genius-invokation not found at vendor/genius-invokation or ../genius-invokation. \
         Run `git submodule update --init` and `pnpm --filter @gi-tcg/core... --filter @gi-tcg/data... build`."
    );
}

fn run_retaim_diff(args: &[&str]) {
    let bin = env!("CARGO_BIN_EXE_retaim-diff");
    let gi_repo = resolve_gi_repo();
    let status = Command::new(bin)
        .args(args)
        .arg("--gi-repo")
        .arg(&gi_repo)
        .status()
        .expect("failed to execute retaim-diff binary");
    assert!(
        status.success(),
        "retaim-diff {args:?} failed with status {status}"
    );
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_all_603_skills_zero_diff() {
    run_retaim_diff(&["micro-skills", "--scope", "all", "--fail-on-diff"]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_all_492_cards_zero_diff() {
    run_retaim_diff(&["micro-cards", "--scope", "all", "--fail-on-diff"]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_classic_meta_lockstep_fuzz_omni() {
    run_retaim_diff(&[
        "fuzz",
        "--mode",
        "meta",
        "--games",
        "30",
        "--max-steps",
        "36",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_classic_meta_lockstep_fuzz_real_dice() {
    run_retaim_diff(&[
        "fuzz",
        "--mode",
        "meta",
        "--games",
        "30",
        "--max-steps",
        "36",
        "--real-dice",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_certify_all_149_playable_chars_omni() {
    run_retaim_diff(&[
        "certify-chars",
        "--games",
        "1",
        "--max-steps",
        "40",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_certify_all_149_playable_chars_real_dice() {
    run_retaim_diff(&[
        "certify-chars",
        "--games",
        "1",
        "--max-steps",
        "40",
        "--real-dice",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_certify_all_493_playable_cards_omni() {
    run_retaim_diff(&[
        "certify-cards",
        "--games",
        "1",
        "--max-steps",
        "36",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_certify_all_493_playable_cards_real_dice() {
    run_retaim_diff(&[
        "certify-cards",
        "--games",
        "1",
        "--max-steps",
        "36",
        "--real-dice",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_v73_meta_toml_decks_omni() {
    let decks = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../decks/meta.toml");
    run_retaim_diff(&[
        "fuzz",
        "--decks",
        decks.to_str().unwrap(),
        "--games",
        "20",
        "--max-steps",
        "40",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_v73_meta_toml_decks_real_dice() {
    let decks = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../decks/meta.toml");
    run_retaim_diff(&[
        "fuzz",
        "--decks",
        decks.to_str().unwrap(),
        "--games",
        "20",
        "--max-steps",
        "40",
        "--real-dice",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_adversarial_stress_omni() {
    run_retaim_diff(&[
        "adversarial",
        "--games",
        "2",
        "--max-steps",
        "45",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn diff_parity_adversarial_stress_real_dice() {
    run_retaim_diff(&[
        "adversarial",
        "--games",
        "2",
        "--max-steps",
        "45",
        "--real-dice",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule with vitest; run with --ignored"]
fn diff_parity_upstream_v73_edge_cases() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gi_repo = resolve_gi_repo();
    let cfg_path = root
        .join("tools/capture_vitest.config.mjs")
        .canonicalize()
        .expect("capture_vitest.config.mjs must exist");
    let trace_path = std::env::temp_dir().join(format!(
        "retaim_upstream_v73_traces_{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&trace_path);

    let vitest_bin = gi_repo.join("node_modules/.bin/vitest");
    let capture_status = Command::new(&vitest_bin)
        .current_dir(&gi_repo)
        .env("GI_REPO_DIR", &gi_repo)
        .env("UPSTREAM_TRACE_OUT", &trace_path)
        .args(["run", "--config"])
        .arg(&cfg_path)
        .arg("packages/test/__tests__")
        .status()
        .expect("failed to execute upstream vitest trace capture");
    assert!(
        capture_status.success(),
        "upstream vitest capture failed with status {capture_status}"
    );

    let bin = env!("CARGO_BIN_EXE_retaim-diff");
    let replay_status = Command::new(bin)
        .args(["upstream-traces", "--traces"])
        .arg(&trace_path)
        .arg("--fail-on-diff")
        .status()
        .expect("failed to execute retaim-diff upstream-traces");
    let _ = std::fs::remove_file(&trace_path);
    assert!(
        replay_status.success(),
        "retaim-diff upstream-traces failed with status {replay_status}"
    );
}
