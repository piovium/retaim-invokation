// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Shared zero-burn pure-Rust RL environment, deck pool resolver, and target math
// reused verbatim by both `retaim-ai` (Burn) and `retaim-py` (PyO3/PyTorch).

pub mod decks;
pub mod rl_targets;
pub mod vec_env;

pub const ARCH_NAME: &str = "v6.0-final-alt-a1-qwen-g132";
/// Expected tensor-shape contract stored in `.safetensors` `__metadata__["dims"]`.
pub const SAFETENSORS_DIMS_STR: &str = "2436,96,24,122,64,64";
pub const UPSTREAM_TOML: &str = include_str!("../../../UPSTREAM.toml");

pub fn parse_upstream_field(key: &str) -> String {
    UPSTREAM_TOML
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once('='))
        .find(|(k, _)| k.trim() == key)
        .map(|(_, v)| v.trim().trim_matches('"').to_string())
        .unwrap_or_else(|| "unknown".to_string())
}
