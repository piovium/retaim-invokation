//! Core primitive enums and compact identifiers aligned with genius-invokation proto definitions.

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

    /// Compact index 0..8 for Cryo..Omni.
    #[inline(always)]
    pub const fn idx(self) -> usize {
        (self as u8).saturating_sub(1) as usize
    }

    #[inline(always)]
    pub const fn from_idx(idx: usize) -> Self {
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
    /// Coexisting Cryo + Dendro aura (`(Dendro << 4) | Cryo = 0x71`).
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
    pub const fn swirl_damage_type(self) -> Option<DamageType> {
        match self {
            Self::SwirlCryo => Some(DamageType::Cryo),
            Self::SwirlHydro => Some(DamageType::Hydro),
            Self::SwirlPyro => Some(DamageType::Pyro),
            Self::SwirlElectro => Some(DamageType::Electro),
            _ => None,
        }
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

/// Bitmask for lunar reaction overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LunarFlags(pub u8);

impl LunarFlags {
    pub const ELECTRO_CHARGED: u8 = 1 << 0;
    pub const BLOOM: u8 = 1 << 1;
    pub const CRYSTALLIZE_HYDRO: u8 = 1 << 2;
}

/// Official genius-invokation numeric definition ID (e.g. 1401 = Fischl, 332001 = The Bestest Travel Companion).
pub type OfficialId = u32;

/// Compact internal index into static registry tables.
pub type DefIdx = u16;
pub const INVALID_DEF: DefIdx = u16::MAX;
