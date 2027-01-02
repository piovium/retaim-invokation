// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Protobuf definitions compiled directly from `piovium/genius-invokation/proto/*.proto`
// plus HTTP+SSE client bridge and event-sourced `ShadowSession` for live matches.

pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/_.rs"));
}

pub mod action_map;
pub mod bot_api;
pub mod bridge;
pub mod client;
pub mod codec;
pub mod dice_opt;
pub mod entity_vars;
pub mod session;
mod shadow_counters;

#[cfg(test)]
mod registry_invariants_tests;
