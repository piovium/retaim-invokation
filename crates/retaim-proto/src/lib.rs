// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Protobuf definitions compiled directly from `piovium/genius-invokation/proto/*.proto`
// plus HTTP+SSE client bridge to play live matches on the existing server.

pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/_.rs"));
}

pub mod bridge;
pub mod client;
