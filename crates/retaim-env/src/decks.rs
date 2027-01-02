// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Shared deck pool resolution and deterministic held-out generalization splits.

use std::path::Path;

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::{
    DeckPool, OwnedDeckSpec, VERIFIED_CHAR_IDS, generate_synergy_deck, mutate_deck, verify_deck,
};
use retaim_core::rng::MinStdRng;
use retaim_core::share_code::decode_share_code;

/// Built-in copy of the v6.0 two-phase curriculum `decks/v6_curriculum.toml` pool embedded at compile time.
const EMBEDDED_V6_CURRICULUM_TOML: &str = include_str!("../../../decks/v6_curriculum.toml");

/// Fallible deck pool resolver shared across `retaim-ai`, `retaim-env`, and `bot-service`.
pub fn try_resolve_deck_pool(spec: Option<&str>) -> Result<DeckPool, String> {
    match spec {
        None | Some("meta") | Some("v7.3") | Some("latest") => Ok(DeckPool::builtin_v73()),
        Some("classic") => Ok(DeckPool::classic_meta()),
        Some("v6") | Some("v6-curriculum") => DeckPool::from_toml_str(
            &REGISTRY_V2,
            "embedded:v6_curriculum",
            EMBEDDED_V6_CURRICULUM_TOML,
        ),
        Some("universal_v6") => {
            let rel = Path::new("decks/universal_v6.toml");
            let path = if rel.exists() {
                rel.to_path_buf()
            } else {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../decks/universal_v6.toml")
            };
            DeckPool::from_file(&REGISTRY_V2, &path).map_err(|e| {
                format!(
                    "failed to load --decks universal_v6 ({}): {e}",
                    path.display()
                )
            })
        }
        Some(path) => DeckPool::from_file(&REGISTRY_V2, Path::new(path))
            .map_err(|e| format!("failed to load --decks {path}: {e}")),
    }
}

pub fn resolve_deck_pool(spec: Option<&str>) -> DeckPool {
    try_resolve_deck_pool(spec).unwrap_or_else(|e| panic!("{e}"))
}

/// Resolve an asymmetric focus-deck pool from `"v7.3"` / `"meta"` / `"classic"` / `"v6"` /
/// `"v6-curriculum"` / `"universal_v6"`, a TOML path, or comma-separated 68-char GI TCG share code(s).
pub fn resolve_focus_deck_pool(spec: &str) -> DeckPool {
    let trimmed = spec.trim();
    if matches!(
        trimmed,
        "v7.3" | "latest" | "meta" | "classic" | "v6" | "v6-curriculum" | "universal_v6"
    ) || trimmed.ends_with(".toml")
        || Path::new(trimmed).exists()
    {
        return resolve_deck_pool(Some(if trimmed == "meta" { "v7.3" } else { trimmed }));
    }
    let mut decks = Vec::new();
    for (idx, raw_code) in trimmed.split(',').enumerate() {
        let code = raw_code.trim();
        if code.is_empty() {
            continue;
        }
        let (chars, cards) = decode_share_code(&REGISTRY_V2, code)
            .unwrap_or_else(|e| panic!("invalid --focus-decks share code #{idx}: {e}"));
        let spec = OwnedDeckSpec {
            name: format!("focus_{idx}"),
            characters: chars,
            cards,
            weight: 1.0,
            tags: vec!["focus".to_string()],
        };
        verify_deck(&REGISTRY_V2, &spec)
            .unwrap_or_else(|e| panic!("illegal --focus-decks share code #{idx}: {e}"));
        decks.push(spec);
    }
    DeckPool::from_owned("cli:focus_codes", decks)
        .unwrap_or_else(|e| panic!("failed to build --focus-decks pool: {e}"))
}

/// Build a deterministic mutated-meta deck pool (swapping 4-8 cards legally per deck).
pub fn build_mutated_meta_pool(base_pool: &DeckPool, seed: u32) -> DeckPool {
    let mut rng = MinStdRng::new(seed.max(1));
    let decks: Vec<OwnedDeckSpec> = base_pool
        .decks
        .iter()
        .map(|d| mutate_deck(&REGISTRY_V2, d, &mut rng))
        .collect();
    DeckPool::from_owned(format!("{}-mutated", base_pool.source), decks)
        .expect("mutated meta decks must form a valid pool")
}

/// Build a deterministic held-out unseen-synergy deck pool from all 149 verified characters.
pub fn build_unseen_synergy_pool(count: usize, seed: u32) -> DeckPool {
    let mut rng = MinStdRng::new(seed.max(1));
    let decks: Vec<OwnedDeckSpec> = (0..count.max(2))
        .map(|_| generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, &mut rng))
        .collect();
    DeckPool::from_owned("unseen-synergy".to_string(), decks)
        .expect("generated synergy decks must form a valid pool")
}
