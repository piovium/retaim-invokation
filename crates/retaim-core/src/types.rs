// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Core primitive enums, tag bitmasks, and compact identifiers aligned with genius-invokation protos.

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
    pub const ALL_ELEMENTS: [DiceType; 7] = [
        DiceType::Cryo,
        DiceType::Hydro,
        DiceType::Pyro,
        DiceType::Electro,
        DiceType::Anemo,
        DiceType::Geo,
        DiceType::Dendro,
    ];

    pub const ALL: [DiceType; 8] = [
        DiceType::Cryo,
        DiceType::Hydro,
        DiceType::Pyro,
        DiceType::Electro,
        DiceType::Anemo,
        DiceType::Geo,
        DiceType::Dendro,
        DiceType::Omni,
    ];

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

    #[inline(always)]
    pub const fn idx(self) -> usize {
        debug_assert!(!matches!(self, Self::Unspecified));
        (self as u8).saturating_sub(1) as usize
    }

    #[inline(always)]
    pub const fn from_idx(idx: usize) -> Self {
        debug_assert!(idx < 8);
        Self::from_u8((idx as u8) + 1)
    }

    #[inline(always)]
    pub const fn to_damage_type(self) -> DamageType {
        match self {
            Self::Cryo => DamageType::Cryo,
            Self::Hydro => DamageType::Hydro,
            Self::Pyro => DamageType::Pyro,
            Self::Electro => DamageType::Electro,
            Self::Anemo => DamageType::Anemo,
            Self::Geo => DamageType::Geo,
            Self::Dendro => DamageType::Dendro,
            _ => DamageType::Physical,
        }
    }
}

/// Character weapon & faction tag bitmask.
pub mod char_tag {
    pub const NONE: u32 = 0;
    pub const SWORD: u32 = 1 << 0;
    pub const CLAYMORE: u32 = 1 << 1;
    pub const POLE: u32 = 1 << 2;
    pub const BOW: u32 = 1 << 3;
    pub const CATALYST: u32 = 1 << 4;
    pub const OTHER_WEAPON: u32 = 1 << 5;
    pub const WEAPON_MASK: u32 = 0x3F;

    pub const MONDSTADT: u32 = 1 << 8;
    pub const LIYUE: u32 = 1 << 9;
    pub const INAZUMA: u32 = 1 << 10;
    pub const SUMERU: u32 = 1 << 11;
    pub const FONTAINE: u32 = 1 << 12;
    pub const NATLAN: u32 = 1 << 13;
    pub const FATUI: u32 = 1 << 14;
    pub const MONSTER: u32 = 1 << 15;
    pub const HILICHURL: u32 = 1 << 16;
    pub const EREMITE: u32 = 1 << 17;
    pub const ARKHE_PNEUMA: u32 = 1 << 18;
    pub const ARKHE_OUSIA: u32 = 1 << 19;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DamageType {
    #[default]
    Physical = 0,
    Cryo = 1,
    Hydro = 2,
    Pyro = 3,
    Electro = 4,
    Anemo = 5,
    Geo = 6,
    Dendro = 7,
    Piercing = 8,
    Heal = 9,
}

impl DamageType {
    #[inline(always)]
    pub const fn is_elemental(self) -> bool {
        matches!(
            self,
            Self::Cryo
                | Self::Hydro
                | Self::Pyro
                | Self::Electro
                | Self::Anemo
                | Self::Geo
                | Self::Dendro
        )
    }
}

/// Element aura on a character, matching `proto/enums.proto` (`AuraType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Aura {
    #[default]
    None = 0,
    Cryo = 1,
    Hydro = 2,
    Pyro = 3,
    Electro = 4,
    Dendro = 7,
    CryoDendro = 0x71,
}

impl Aura {
    #[inline(always)]
    pub const fn table_idx(self) -> usize {
        match self {
            Self::None => 0,
            Self::Cryo => 1,
            Self::Hydro => 2,
            Self::Pyro => 3,
            Self::Electro => 4,
            Self::Dendro => 5,
            Self::CryoDendro => 6,
        }
    }

    #[inline(always)]
    pub const fn from_proto(v: i32) -> Self {
        match v {
            1 => Self::Cryo,
            2 => Self::Hydro,
            3 => Self::Pyro,
            4 => Self::Electro,
            7 => Self::Dendro,
            0x71 => Self::CryoDendro,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Reaction {
    Melt = 101,
    Vaporize = 102,
    Overloaded = 103,
    Superconduct = 104,
    ElectroCharged = 105,
    Frozen = 106,
    SwirlCryo = 107,
    SwirlHydro = 108,
    SwirlPyro = 109,
    SwirlElectro = 110,
    CrystallizeCryo = 111,
    CrystallizeHydro = 112,
    CrystallizePyro = 113,
    CrystallizeElectro = 114,
    Burning = 115,
    Bloom = 116,
    Quicken = 117,
    LunarElectroCharged = 3001,
    LunarBloom = 3002,
    LunarCrystallizeHydro = 3003,
}

impl Reaction {
    #[inline(always)]
    pub const fn bit(self) -> u32 {
        match self {
            Reaction::Melt => 1 << 0,
            Reaction::Vaporize => 1 << 1,
            Reaction::Overloaded => 1 << 2,
            Reaction::Superconduct => 1 << 3,
            Reaction::ElectroCharged => 1 << 4,
            Reaction::Frozen => 1 << 5,
            Reaction::SwirlCryo => 1 << 6,
            Reaction::SwirlHydro => 1 << 7,
            Reaction::SwirlPyro => 1 << 8,
            Reaction::SwirlElectro => 1 << 9,
            Reaction::CrystallizeCryo => 1 << 10,
            Reaction::CrystallizeHydro => 1 << 11,
            Reaction::CrystallizePyro => 1 << 12,
            Reaction::CrystallizeElectro => 1 << 13,
            Reaction::Burning => 1 << 14,
            Reaction::Bloom => 1 << 15,
            Reaction::Quicken => 1 << 16,
            Reaction::LunarElectroCharged => 1 << 17,
            Reaction::LunarBloom => 1 << 18,
            Reaction::LunarCrystallizeHydro => 1 << 19,
        }
    }

    #[inline(always)]
    pub const fn swirl_damage_type(self) -> Option<DamageType> {
        match self {
            Self::SwirlCryo => Some(DamageType::Cryo),
            Self::SwirlHydro => Some(DamageType::Hydro),
            Self::SwirlPyro => Some(DamageType::Pyro),
            Self::SwirlElectro => Some(DamageType::Electro),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn is_electro_related(self) -> bool {
        matches!(
            self,
            Self::Overloaded
                | Self::Superconduct
                | Self::ElectroCharged
                | Self::SwirlElectro
                | Self::CrystallizeElectro
                | Self::Quicken
                | Self::LunarElectroCharged
        )
    }

    #[inline(always)]
    pub const fn is_lunar(self) -> bool {
        matches!(
            self,
            Self::LunarElectroCharged | Self::LunarBloom | Self::LunarCrystallizeHydro
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Phase {
    #[default]
    InitHands = 0,
    InitActives = 1,
    Roll = 2,
    Action = 3,
    End = 4,
    GameEnd = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SkillType {
    #[default]
    Normal = 0,
    Elemental = 1,
    Burst = 2,
    Passive = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CardKind {
    #[default]
    Event = 1,
    Support = 5,
    Equipment = 6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum EquipmentSlot {
    #[default]
    Talent = 0,
    Weapon = 1,
    Artifact = 2,
    Technique = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum PlungingStatus {
    #[default]
    None = 0,
    Eligible = 1,
    Consumed = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LunarFlags(pub u8);

impl LunarFlags {
    pub const ELECTRO_CHARGED: u8 = 1 << 0;
    pub const BLOOM: u8 = 1 << 1;
    pub const CRYSTALLIZE_HYDRO: u8 = 1 << 2;
}

pub type OfficialId = u32;
pub type DefIdx = u16;
pub const INVALID_DEF: DefIdx = u16::MAX;
