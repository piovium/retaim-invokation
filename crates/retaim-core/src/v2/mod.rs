// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Next-generation GTS-compiled EventBatch micro-kernel (zero hardcoded card special cases).

pub mod canonical;
pub mod context;
pub mod defs;
pub mod events;
pub mod game;
#[rustfmt::skip]
pub mod generated;
pub mod gts_bus;
pub mod gts_ir;
pub mod hook_rt;
pub mod primitives;
pub mod query_rt;
pub mod resolver;
pub mod rl;
pub mod state;
pub mod types;
