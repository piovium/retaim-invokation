// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Integrated v2 GTS-compiled differential parity test suite against the pinned
// `vendor/genius-invokation` git submodule (`@gi-tcg/core` + `@gi-tcg/data` v7.3.0).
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

fn run_v2_diff(args: &[&str]) {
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
#[ignore = "requires built vendor/genius-invokation submodule with vitest; run with --ignored"]
fn v2_parity_all_190_upstream_vitest_traces_zero_diff() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gi_repo = resolve_gi_repo();
    let trace_path = std::env::temp_dir().join(format!(
        "retaim_v2_upstream_traces_{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&trace_path);

    let capture_status = Command::new("node")
        .current_dir(&root)
        .args([
            "ts/src/capture/run_capture.ts",
            "--gi-repo",
            gi_repo.to_str().unwrap(),
            "--out",
            trace_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to execute ts/src/capture/run_capture.ts");
    assert!(
        capture_status.success(),
        "upstream vitest trace capture failed with status {capture_status}"
    );

    let bin = env!("CARGO_BIN_EXE_retaim-diff");
    let replay_status = Command::new(bin)
        .args(["v2-upstream", "--traces"])
        .arg(&trace_path)
        .args(["--min-traces", "190", "--fail-on-diff"])
        .status()
        .expect("failed to execute retaim-diff v2-upstream");
    let _ = std::fs::remove_file(&trace_path);
    assert!(
        replay_status.success(),
        "retaim-diff v2-upstream failed with status {replay_status}"
    );
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn v2_parity_zero_sync_fuzz_real_dice() {
    run_v2_diff(&[
        "v2-fuzz",
        "--games",
        "50",
        "--max-steps",
        "150",
        "--real-dice",
        "--fail-on-diff",
    ]);
}

#[test]
#[ignore = "requires built vendor/genius-invokation submodule; run with --ignored"]
fn v2_parity_zero_sync_fuzz_always_omni() {
    run_v2_diff(&[
        "v2-fuzz",
        "--games",
        "30",
        "--max-steps",
        "150",
        "--always-omni",
        "--fail-on-diff",
    ]);
}
