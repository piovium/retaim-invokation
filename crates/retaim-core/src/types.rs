// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Core dice enum and official card/character identifier type shared across crates.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DiceType {
    #[default]
    Unspecified = 0,
    Cryo = 1,
    Hydro = 2,
    Pyro = 3,
    Electro = 4,
    Anemo = 5,
    Geo = 6,
    Dendro = 7,
    Omni = 8,
}

impl DiceType {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Cryo,
            2 => Self::Hydro,
            3 => Self::Pyro,
            4 => Self::Electro,
            5 => Self::Anemo,
            6 => Self::Geo,
            7 => Self::Dendro,
            8 => Self::Omni,
            _ => Self::Unspecified,
        }
    }
}

pub type OfficialId = u32;
