// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Placeholder module populated by `cargo run -p retaim-data-gen` from
// `piovium/genius-invokation/packages/data/src/**/*.gts`.

use crate::types::OfficialId;

#[derive(Clone, Copy, Debug)]
pub struct CatalogEntry {
    pub official_id: OfficialId,
    pub kind: &'static str,
    pub name: &'static str,
    pub cost_total: u8,
    pub hp: i8,
    pub energy: u8,
}

pub static FULL_CATALOG: &[CatalogEntry] = &[];
