// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-ignored-fields Differential Parity Verifier for the v2 GTS-compiled engine:
// - `v2-upstream`: replay all 190/190 official GI v7.3.0 Vitest full-state traces
// - `v2-fuzz`:     strict zero-sync real-RNG lockstep fuzzer against live `@gi-tcg/core`

mod v2_diff;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn default_gi_repo() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let vendor = root.join("vendor/genius-invokation");
    if vendor.join("packages/core/dist/index.js").exists() {
        vendor
    } else {
        root.parent().unwrap().join("genius-invokation")
    }
}

fn default_worker_script() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("ts/src/oracle/worker.ts")
}

fn print_usage() {
    eprintln!(
        "Usage: retaim-diff <subcommand> [options]\n\n\
         Subcommands:\n  \
           v2-upstream --traces <path> [--filter <substr>] [--min-traces N] [--fail-on-diff]\n  \
           v2-fuzz [--games N] [--seed S] [--max-steps M] [--real-dice | --always-omni]\n          \
                   [--decks v7.3|classic|all] [--gi-repo <dir>] [--worker <path>] [--fail-on-diff]"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::FAILURE;
    };

    let mut fail_on_diff = false;
    let mut i = 1usize;
    match cmd {
        "v2-upstream" => {
            let mut traces_path: Option<PathBuf> = None;
            let mut filter: Option<String> = None;
            let mut min_traces = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--traces" => {
                        i += 1;
                        traces_path = args.get(i).map(PathBuf::from);
                    }
                    "--filter" => {
                        i += 1;
                        filter = args.get(i).cloned();
                    }
                    "--min-traces" => {
                        i += 1;
                        let Some(val) = args.get(i).and_then(|s| s.parse().ok()) else {
                            eprintln!("--min-traces requires a non-negative integer");
                            return ExitCode::FAILURE;
                        };
                        min_traces = val;
                    }
                    "--fail-on-diff" => fail_on_diff = true,
                    other => {
                        eprintln!("unknown option: {other}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            let Some(path) = traces_path else {
                eprintln!("v2-upstream requires --traces <path>");
                return ExitCode::FAILURE;
            };
            let failures = v2_diff::run_v2_upstream_traces(&path, filter.as_deref(), min_traces);
            if fail_on_diff && failures > 0 {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        "v2-fuzz" => {
            let mut gi_repo = default_gi_repo();
            let mut worker_script = default_worker_script();
            let mut games = 20usize;
            let mut seed = 42u32;
            let mut max_steps = 150usize;
            let mut always_omni = true;
            let mut deck_spec: Option<String> = None;
            while i < args.len() {
                match args[i].as_str() {
                    "--gi-repo" => {
                        i += 1;
                        if let Some(p) = args.get(i) {
                            gi_repo = PathBuf::from(p);
                        }
                    }
                    "--worker" => {
                        i += 1;
                        if let Some(p) = args.get(i) {
                            worker_script = PathBuf::from(p);
                        }
                    }
                    "--games" => {
                        i += 1;
                        if let Some(n) = args.get(i).and_then(|s| s.parse().ok()) {
                            games = n;
                        }
                    }
                    "--seed" => {
                        i += 1;
                        if let Some(s) = args.get(i).and_then(|s| s.parse().ok()) {
                            seed = s;
                        }
                    }
                    "--max-steps" => {
                        i += 1;
                        if let Some(m) = args.get(i).and_then(|s| s.parse().ok()) {
                            max_steps = m;
                        }
                    }
                    "--real-dice" => always_omni = false,
                    "--always-omni" => always_omni = true,
                    "--decks" => {
                        i += 1;
                        deck_spec = args.get(i).cloned();
                    }
                    "--fail-on-diff" => fail_on_diff = true,
                    other => {
                        eprintln!("unknown option: {other}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            let failures = v2_diff::run_v2_fuzz(
                &gi_repo,
                &worker_script,
                games,
                seed,
                max_steps,
                always_omni,
                deck_spec.as_deref(),
            );
            if fail_on_diff && failures > 0 {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
