// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! O(1) compile-time elemental reaction table matching `genius-invokation/packages/core/src/base/reaction.ts`.

use crate::types::{Aura, DamageType, LunarFlags, Reaction};

const TABLE: [[(Aura, Option<Reaction>); 7]; 7] = [
    // Aura::None
    [
        (Aura::Cryo, None),
        (Aura::Hydro, None),
        (Aura::Pyro, None),
        (Aura::Electro, None),
        (Aura::None, None),
        (Aura::None, None),
        (Aura::Dendro, None),
    ],
    // Aura::Cryo
    [
        (Aura::Cryo, None),
        (Aura::None, Some(Reaction::Frozen)),
        (Aura::None, Some(Reaction::Melt)),
        (Aura::None, Some(Reaction::Superconduct)),
        (Aura::None, Some(Reaction::SwirlCryo)),
        (Aura::None, Some(Reaction::CrystallizeCryo)),
        (Aura::CryoDendro, None),
    ],
    // Aura::Hydro
    [
        (Aura::None, Some(Reaction::Frozen)),
        (Aura::Hydro, None),
        (Aura::None, Some(Reaction::Vaporize)),
        (Aura::None, Some(Reaction::ElectroCharged)),
        (Aura::None, Some(Reaction::SwirlHydro)),
        (Aura::None, Some(Reaction::CrystallizeHydro)),
        (Aura::None, Some(Reaction::Bloom)),
    ],
    // Aura::Pyro
    [
        (Aura::None, Some(Reaction::Melt)),
        (Aura::None, Some(Reaction::Vaporize)),
        (Aura::Pyro, None),
        (Aura::None, Some(Reaction::Overloaded)),
        (Aura::None, Some(Reaction::SwirlPyro)),
        (Aura::None, Some(Reaction::CrystallizePyro)),
        (Aura::None, Some(Reaction::Burning)),
    ],
    // Aura::Electro
    [
        (Aura::None, Some(Reaction::Superconduct)),
        (Aura::None, Some(Reaction::ElectroCharged)),
        (Aura::None, Some(Reaction::Overloaded)),
        (Aura::Electro, None),
        (Aura::None, Some(Reaction::SwirlElectro)),
        (Aura::None, Some(Reaction::CrystallizeElectro)),
        (Aura::None, Some(Reaction::Quicken)),
    ],
    // Aura::Dendro
    [
        (Aura::CryoDendro, None),
        (Aura::None, Some(Reaction::Bloom)),
        (Aura::None, Some(Reaction::Burning)),
        (Aura::None, Some(Reaction::Quicken)),
        (Aura::Dendro, None),
        (Aura::Dendro, None),
        (Aura::Dendro, None),
    ],
    // Aura::CryoDendro
    [
        (Aura::CryoDendro, None),
        (Aura::Dendro, Some(Reaction::Frozen)),
        (Aura::Dendro, Some(Reaction::Melt)),
        (Aura::Dendro, Some(Reaction::Superconduct)),
        (Aura::Dendro, Some(Reaction::SwirlCryo)),
        (Aura::Dendro, Some(Reaction::CrystallizeCryo)),
        (Aura::CryoDendro, None),
    ],
];

#[inline(always)]
pub const fn resolve_reaction(
    target_aura: Aura,
    damage_type: DamageType,
    lunar: LunarFlags,
) -> (Aura, Option<Reaction>) {
    if !damage_type.is_elemental() {
        return (target_aura, None);
    }
    let dmg_idx = (damage_type as usize) - 1;
    let (new_aura, raw_reaction) = TABLE[target_aura.table_idx()][dmg_idx];
    let reaction = match raw_reaction {
        Some(Reaction::ElectroCharged) if (lunar.0 & LunarFlags::ELECTRO_CHARGED) != 0 => {
            Some(Reaction::LunarElectroCharged)
        }
        Some(Reaction::Bloom) if (lunar.0 & LunarFlags::BLOOM) != 0 => Some(Reaction::LunarBloom),
        Some(Reaction::CrystallizeHydro) if (lunar.0 & LunarFlags::CRYSTALLIZE_HYDRO) != 0 => {
            Some(Reaction::LunarCrystallizeHydro)
        }
        other => other,
    };
    (new_aura, reaction)
}

/// Bonus damage directly added to the triggering hit by the reaction.
#[inline(always)]
pub const fn reaction_bonus_damage(r: Reaction) -> i8 {
    match r {
        Reaction::Melt | Reaction::Vaporize | Reaction::Overloaded => 2,
        Reaction::Superconduct
        | Reaction::ElectroCharged
        | Reaction::Frozen
        | Reaction::CrystallizeCryo
        | Reaction::CrystallizeHydro
        | Reaction::CrystallizePyro
        | Reaction::CrystallizeElectro
        | Reaction::Burning
        | Reaction::Bloom
        | Reaction::Quicken
        | Reaction::LunarBloom
        | Reaction::LunarCrystallizeHydro => 1,
        Reaction::SwirlCryo
        | Reaction::SwirlHydro
        | Reaction::SwirlPyro
        | Reaction::SwirlElectro
        | Reaction::LunarElectroCharged => 0,
    }
}
