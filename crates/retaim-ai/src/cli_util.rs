// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Shared CLI argument parsing, search-flag binding, and help helpers for `retaim-ai`.

use retaim_search::generated_cli;
use retaim_search::search_nn::BeliefSearchConfig;

pub(crate) fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

pub(crate) fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str) -> Option<T>
where
    T::Err: std::fmt::Display,
{
    arg_val(args, flag).map(|raw| {
        raw.parse::<T>()
            .unwrap_or_else(|e| panic!("invalid value for {flag} (`{raw}`): {e}"))
    })
}

pub(crate) fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

pub(crate) fn print_top_usage() {
    eprintln!(
        "Usage: retaim-ai <eval|bot|bot-service|koth|arena|stdio-bot|verify-parity|analyze|puzzle-mine|eval-replays|diag-v12> [options]"
    );
    eprintln!("Run `retaim-ai <subcommand> --help` for subcommand usage.");
}

pub(crate) fn parse_search_cfg_with_defaults(
    args: &[String],
    mut cfg: BeliefSearchConfig,
) -> BeliefSearchConfig {
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        if generated_cli::SEARCH_VALUE_FLAGS.contains(&flag) {
            let val = args.get(i + 1).map(String::as_str);
            generated_cli::apply_search_flag(&mut cfg, flag, "", val)
                .unwrap_or_else(|e| panic!("retaim-ai: {e}"));
            i += 2;
            continue;
        }
        if generated_cli::SEARCH_BOOL_FLAGS.contains(&flag) {
            generated_cli::apply_search_flag(&mut cfg, flag, "", None)
                .unwrap_or_else(|e| panic!("retaim-ai: {e}"));
        }
        i += 1;
    }
    cfg
}

pub(crate) fn validate_cli_flags(
    cmd: &str,
    args: &[String],
    value_flags: &[&str],
    bool_flags: &[&str],
) {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            assert!(
                i + 1 < args.len(),
                "retaim-ai {cmd}: flag `{a}` requires a value"
            );
            i += 2;
        } else if bool_flags.contains(&a) {
            i += 1;
        } else {
            panic!("retaim-ai {cmd}: unknown flag `{a}`");
        }
    }
}
