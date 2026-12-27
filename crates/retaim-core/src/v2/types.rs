// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Core primitive types for the v2 GTS-compiled EventBatch micro-kernel.
// Numeric discriminants match upstream `@gi-tcg/typings` 1:1.

use crate::fixed_vec::FixedVec;

pub type OfficialId = u32;
pub type DefIdx = u16;
pub type SkillIdx = u16;
pub type QueryIdx = u16;
pub type FilterIdx = u16;
pub type HookIdx = u16;
pub type VarId = u8;

pub const INVALID_DEF: DefIdx = u16::MAX;
pub const INVALID_SKILL: SkillIdx = u16::MAX;
pub const INVALID_HOOK: HookIdx = u16::MAX;
pub const INVALID_FILTER: FilterIdx = u16::MAX;
pub const INVALID_UID: u16 = 0;

/// Monotonic per-match unique entity handle (1..=65535; 0 = none).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Uid(pub u16);

impl Uid {
    pub const NONE: Self = Self(0);

    #[inline(always)]
    pub const fn is_some(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

/// Zero-alloc stack-allocated list of entity handles (matches upstream query result order).
pub type EntityList = FixedVec<Uid, 32>;

/// Exact upstream `@gi-tcg/typings::DiceType` / `DiceRequirementType` numeric values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DiceKind {
    #[default]
    Void = 0,
    Cryo = 1,
    Hydro = 2,
    Pyro = 3,
    Electro = 4,
    Anemo = 5,
    Geo = 6,
    Dendro = 7,
    /// `DiceType::Omni` in dice pools, `DiceRequirementType::Aligned` in cost requirements.
    OmniOrAligned = 8,
    Energy = 9,
    Legend = 10,
    SpecialEnergy = 11,
}

impl DiceKind {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Void,
            1 => Self::Cryo,
            2 => Self::Hydro,
            3 => Self::Pyro,
            4 => Self::Electro,
            5 => Self::Anemo,
            6 => Self::Geo,
            7 => Self::Dendro,
            8 => Self::OmniOrAligned,
            9 => Self::Energy,
            10 => Self::Legend,
            11 => Self::SpecialEnergy,
            _ => Self::Void,
        }
    }

    #[inline(always)]
    pub const fn is_basic_elem(self) -> bool {
        let v = self as u8;
        v >= 1 && v <= 7
    }

    #[inline(always)]
    pub const fn is_dice_req(self) -> bool {
        (self as u8) <= 8
    }

    /// Map basic element `1..=7` to its matching `Tag` bit index (same as `DamageKind`).
    #[inline(always)]
    pub const fn to_damage_kind(self) -> DamageKind {
        DamageKind::from_u8(self as u8)
    }

    /// Upstream `diceIndex(d)` (`packages/utils/src/dice.ts:30-32`):
    /// Official GI dice order is Cryo(1), Hydro(2), Pyro(3), Electro(4), Geo(6), Dendro(7), Omni(8), Anemo(9).
    #[inline(always)]
    pub const fn dice_index(self) -> u8 {
        if matches!(self, Self::Anemo) {
            9
        } else {
            self as u8
        }
    }
}

/// Exact upstream `@gi-tcg/typings::DamageType` numeric values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DamageKind {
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

impl DamageKind {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Physical,
            1 => Self::Cryo,
            2 => Self::Hydro,
            3 => Self::Pyro,
            4 => Self::Electro,
            5 => Self::Anemo,
            6 => Self::Geo,
            7 => Self::Dendro,
            8 => Self::Piercing,
            9 => Self::Heal,
            _ => Self::Physical,
        }
    }

    #[inline(always)]
    pub const fn is_elemental(self) -> bool {
        let v = self as u8;
        v >= 1 && v <= 7
    }

    #[inline(always)]
    pub const fn is_swirlable(self) -> bool {
        matches!(self, Self::Cryo | Self::Hydro | Self::Pyro | Self::Electro)
    }

    #[inline(always)]
    pub const fn to_dice_kind(self) -> DiceKind {
        DiceKind::from_u8(self as u8)
    }
}

/// Exact upstream `@gi-tcg/typings::Aura` numeric values (`CryoDendro = 0x71 = 113`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AuraKind {
    #[default]
    None = 0,
    Cryo = 1,
    Hydro = 2,
    Pyro = 3,
    Electro = 4,
    Dendro = 7,
    CryoDendro = 113,
}

impl AuraKind {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Cryo,
            2 => Self::Hydro,
            3 => Self::Pyro,
            4 => Self::Electro,
            7 => Self::Dendro,
            113 => Self::CryoDendro,
            _ => Self::None,
        }
    }
}

/// Exact upstream `@gi-tcg/typings::Reaction` numeric values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ReactionKind {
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

impl ReactionKind {
    #[inline(always)]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            101 => Some(Self::Melt),
            102 => Some(Self::Vaporize),
            103 => Some(Self::Overloaded),
            104 => Some(Self::Superconduct),
            105 => Some(Self::ElectroCharged),
            106 => Some(Self::Frozen),
            107 => Some(Self::SwirlCryo),
            108 => Some(Self::SwirlHydro),
            109 => Some(Self::SwirlPyro),
            110 => Some(Self::SwirlElectro),
            111 => Some(Self::CrystallizeCryo),
            112 => Some(Self::CrystallizeHydro),
            113 => Some(Self::CrystallizePyro),
            114 => Some(Self::CrystallizeElectro),
            115 => Some(Self::Burning),
            116 => Some(Self::Bloom),
            117 => Some(Self::Quicken),
            3001 => Some(Self::LunarElectroCharged),
            3002 => Some(Self::LunarBloom),
            3003 => Some(Self::LunarCrystallizeHydro),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn bonus_damage(self) -> i32 {
        match self {
            Self::Melt | Self::Vaporize | Self::Overloaded => 2,
            Self::SwirlCryo
            | Self::SwirlHydro
            | Self::SwirlPyro
            | Self::SwirlElectro
            | Self::LunarElectroCharged => 0,
            _ => 1,
        }
    }

    /// Upstream `isReactionRelatedTo(reaction, elem)` (`base/reaction.ts`).
    #[inline(always)]
    pub const fn related_to(self, elem: DamageKind) -> bool {
        match elem {
            DamageKind::Cryo => matches!(
                self,
                Self::Melt
                    | Self::Superconduct
                    | Self::Frozen
                    | Self::SwirlCryo
                    | Self::CrystallizeCryo
            ),
            DamageKind::Hydro => matches!(
                self,
                Self::Vaporize
                    | Self::ElectroCharged
                    | Self::LunarElectroCharged
                    | Self::Frozen
                    | Self::SwirlHydro
                    | Self::CrystallizeHydro
                    | Self::LunarCrystallizeHydro
                    | Self::Bloom
                    | Self::LunarBloom
            ),
            DamageKind::Pyro => matches!(
                self,
                Self::Melt
                    | Self::Vaporize
                    | Self::Overloaded
                    | Self::SwirlPyro
                    | Self::CrystallizePyro
                    | Self::Burning
            ),
            DamageKind::Electro => matches!(
                self,
                Self::Overloaded
                    | Self::Superconduct
                    | Self::ElectroCharged
                    | Self::LunarElectroCharged
                    | Self::SwirlElectro
                    | Self::CrystallizeElectro
                    | Self::Quicken
            ),
            DamageKind::Anemo => matches!(
                self,
                Self::SwirlCryo | Self::SwirlHydro | Self::SwirlPyro | Self::SwirlElectro
            ),
            DamageKind::Geo => matches!(
                self,
                Self::CrystallizeCryo
                    | Self::CrystallizeHydro
                    | Self::CrystallizePyro
                    | Self::CrystallizeElectro
                    | Self::LunarCrystallizeHydro
            ),
            DamageKind::Dendro => matches!(
                self,
                Self::Burning | Self::Bloom | Self::LunarBloom | Self::Quicken
            ),
            _ => false,
        }
    }

    #[inline(always)]
    pub const fn is_swirl(self) -> bool {
        matches!(
            self,
            Self::SwirlCryo | Self::SwirlHydro | Self::SwirlPyro | Self::SwirlElectro
        )
    }

    #[inline(always)]
    pub const fn is_crystallize(self) -> bool {
        matches!(
            self,
            Self::CrystallizeCryo
                | Self::CrystallizeHydro
                | Self::CrystallizePyro
                | Self::CrystallizeElectro
                | Self::LunarCrystallizeHydro
        )
    }

    #[inline(always)]
    pub const fn is_lunar(self) -> bool {
        matches!(
            self,
            Self::LunarElectroCharged | Self::LunarBloom | Self::LunarCrystallizeHydro
        )
    }

    #[inline(always)]
    pub const fn swirled_element(self) -> Option<DamageKind> {
        match self {
            Self::SwirlCryo => Some(DamageKind::Cryo),
            Self::SwirlHydro => Some(DamageKind::Hydro),
            Self::SwirlPyro => Some(DamageKind::Pyro),
            Self::SwirlElectro => Some(DamageKind::Electro),
            _ => None,
        }
    }
}

/// Bitmask for `CharacterDef::enabled_lunar_mask`.
pub mod lunar_bit {
    pub const ELECTRO_CHARGED: u8 = 1 << 0;
    pub const BLOOM: u8 = 1 << 1;
    pub const CRYSTALLIZE_HYDRO: u8 = 1 << 2;
}

/// Exact upstream `getReaction(targetAura, dmgType, enabledLunarMask)` (`base/reaction.ts`).
#[inline]
pub const fn resolve_reaction_v2(
    aura: AuraKind,
    dmg_type: DamageKind,
    lunar_mask: u8,
) -> (AuraKind, Option<ReactionKind>) {
    let base = match (aura, dmg_type) {
        // Non-elemental hits never alter aura or react
        (a, DamageKind::Physical | DamageKind::Piercing | DamageKind::Heal) => (a, None),
        // No aura -> apply element (Anemo/Geo never leave aura)
        (AuraKind::None, DamageKind::Cryo) => (AuraKind::Cryo, None),
        (AuraKind::None, DamageKind::Hydro) => (AuraKind::Hydro, None),
        (AuraKind::None, DamageKind::Pyro) => (AuraKind::Pyro, None),
        (AuraKind::None, DamageKind::Electro) => (AuraKind::Electro, None),
        (AuraKind::None, DamageKind::Dendro) => (AuraKind::Dendro, None),
        (AuraKind::None, DamageKind::Anemo | DamageKind::Geo) => (AuraKind::None, None),
        // Cryo aura
        (AuraKind::Cryo, DamageKind::Cryo) => (AuraKind::Cryo, None),
        (AuraKind::Cryo, DamageKind::Hydro) => (AuraKind::None, Some(ReactionKind::Frozen)),
        (AuraKind::Cryo, DamageKind::Pyro) => (AuraKind::None, Some(ReactionKind::Melt)),
        (AuraKind::Cryo, DamageKind::Electro) => (AuraKind::None, Some(ReactionKind::Superconduct)),
        (AuraKind::Cryo, DamageKind::Anemo) => (AuraKind::None, Some(ReactionKind::SwirlCryo)),
        (AuraKind::Cryo, DamageKind::Geo) => (AuraKind::None, Some(ReactionKind::CrystallizeCryo)),
        (AuraKind::Cryo, DamageKind::Dendro) => (AuraKind::CryoDendro, None),
        // Hydro aura
        (AuraKind::Hydro, DamageKind::Cryo) => (AuraKind::None, Some(ReactionKind::Frozen)),
        (AuraKind::Hydro, DamageKind::Hydro) => (AuraKind::Hydro, None),
        (AuraKind::Hydro, DamageKind::Pyro) => (AuraKind::None, Some(ReactionKind::Vaporize)),
        (AuraKind::Hydro, DamageKind::Electro) => {
            (AuraKind::None, Some(ReactionKind::ElectroCharged))
        }
        (AuraKind::Hydro, DamageKind::Anemo) => (AuraKind::None, Some(ReactionKind::SwirlHydro)),
        (AuraKind::Hydro, DamageKind::Geo) => {
            (AuraKind::None, Some(ReactionKind::CrystallizeHydro))
        }
        (AuraKind::Hydro, DamageKind::Dendro) => (AuraKind::None, Some(ReactionKind::Bloom)),
        // Pyro aura
        (AuraKind::Pyro, DamageKind::Cryo) => (AuraKind::None, Some(ReactionKind::Melt)),
        (AuraKind::Pyro, DamageKind::Hydro) => (AuraKind::None, Some(ReactionKind::Vaporize)),
        (AuraKind::Pyro, DamageKind::Pyro) => (AuraKind::Pyro, None),
        (AuraKind::Pyro, DamageKind::Electro) => (AuraKind::None, Some(ReactionKind::Overloaded)),
        (AuraKind::Pyro, DamageKind::Anemo) => (AuraKind::None, Some(ReactionKind::SwirlPyro)),
        (AuraKind::Pyro, DamageKind::Geo) => (AuraKind::None, Some(ReactionKind::CrystallizePyro)),
        (AuraKind::Pyro, DamageKind::Dendro) => (AuraKind::None, Some(ReactionKind::Burning)),
        // Electro aura
        (AuraKind::Electro, DamageKind::Cryo) => (AuraKind::None, Some(ReactionKind::Superconduct)),
        (AuraKind::Electro, DamageKind::Hydro) => {
            (AuraKind::None, Some(ReactionKind::ElectroCharged))
        }
        (AuraKind::Electro, DamageKind::Pyro) => (AuraKind::None, Some(ReactionKind::Overloaded)),
        (AuraKind::Electro, DamageKind::Electro) => (AuraKind::Electro, None),
        (AuraKind::Electro, DamageKind::Anemo) => {
            (AuraKind::None, Some(ReactionKind::SwirlElectro))
        }
        (AuraKind::Electro, DamageKind::Geo) => {
            (AuraKind::None, Some(ReactionKind::CrystallizeElectro))
        }
        (AuraKind::Electro, DamageKind::Dendro) => (AuraKind::None, Some(ReactionKind::Quicken)),
        // Dendro aura
        (AuraKind::Dendro, DamageKind::Cryo) => (AuraKind::CryoDendro, None),
        (AuraKind::Dendro, DamageKind::Hydro) => (AuraKind::None, Some(ReactionKind::Bloom)),
        (AuraKind::Dendro, DamageKind::Pyro) => (AuraKind::None, Some(ReactionKind::Burning)),
        (AuraKind::Dendro, DamageKind::Electro) => (AuraKind::None, Some(ReactionKind::Quicken)),
        (AuraKind::Dendro, DamageKind::Anemo | DamageKind::Geo | DamageKind::Dendro) => {
            (AuraKind::Dendro, None)
        }
        // Coexisting Cryo + Dendro aura (Cryo reacts first; Hydro freezes & leaves Dendro; Pyro melts & leaves Dendro; Electro superconducts & leaves Dendro; Anemo/Geo swirl/crystallize Cryo & leave Dendro)
        (AuraKind::CryoDendro, DamageKind::Cryo | DamageKind::Dendro) => {
            (AuraKind::CryoDendro, None)
        }
        (AuraKind::CryoDendro, DamageKind::Hydro) => (AuraKind::Dendro, Some(ReactionKind::Frozen)),
        (AuraKind::CryoDendro, DamageKind::Pyro) => (AuraKind::Dendro, Some(ReactionKind::Melt)),
        (AuraKind::CryoDendro, DamageKind::Electro) => {
            (AuraKind::Dendro, Some(ReactionKind::Superconduct))
        }
        (AuraKind::CryoDendro, DamageKind::Anemo) => {
            (AuraKind::Dendro, Some(ReactionKind::SwirlCryo))
        }
        (AuraKind::CryoDendro, DamageKind::Geo) => {
            (AuraKind::Dendro, Some(ReactionKind::CrystallizeCryo))
        }
    };
    let remapped = match base.1 {
        Some(ReactionKind::ElectroCharged) if (lunar_mask & lunar_bit::ELECTRO_CHARGED) != 0 => {
            Some(ReactionKind::LunarElectroCharged)
        }
        Some(ReactionKind::Bloom) if (lunar_mask & lunar_bit::BLOOM) != 0 => {
            Some(ReactionKind::LunarBloom)
        }
        Some(ReactionKind::CrystallizeHydro)
            if (lunar_mask & lunar_bit::CRYSTALLIZE_HYDRO) != 0 =>
        {
            Some(ReactionKind::LunarCrystallizeHydro)
        }
        other => other,
    };
    (base.0, remapped)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum PhaseKind {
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
pub enum PlungingKind {
    #[default]
    None = 0,
    Eligible = 1,
    Consumed = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum EntryStatusKind {
    #[default]
    Settled = 0,
    Pending = 1,
    PendingFromDrawn = 2,
    PendingFromTransform = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum EntityKind {
    #[default]
    Character = 0,
    Equipment = 1,
    Status = 2,
    CombatStatus = 3,
    Summon = 4,
    Support = 5,
    EventCard = 6,
    Attachment = 7,
    Extension = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AreaKind {
    #[default]
    Characters = 0,
    CombatStatuses = 1,
    Summons = 2,
    Supports = 3,
    Hands = 4,
    Pile = 5,
    RemovedEntities = 6,
    Extensions = 7,
}

/// Compact 4-byte entity location snapshot (replaces full `EventArg.onTimeState` snapshots!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct EntityArea {
    pub who: u8,
    pub kind: AreaKind,
    /// Owning character UID (for char statuses/equipments) or card UID (for attachments); 0 otherwise.
    pub host_uid: Uid,
}

impl EntityArea {
    pub const NONE: Self = Self {
        who: 255,
        kind: AreaKind::RemovedEntities,
        host_uid: Uid::NONE,
    };

    #[inline(always)]
    pub const fn is_on_stage(self) -> bool {
        matches!(
            self.kind,
            AreaKind::Characters
                | AreaKind::CombatStatuses
                | AreaKind::Summons
                | AreaKind::Supports
        )
    }

    #[inline(always)]
    pub const fn is_off_stage(self) -> bool {
        matches!(self.kind, AreaKind::Hands | AreaKind::Pile)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SkillKind {
    #[default]
    Triggered = 0,
    Passive = 1,
    Normal = 2,
    Elemental = 3,
    Burst = 4,
    Technique = 5,
    PlayCard = 6,
}

impl SkillKind {
    #[inline(always)]
    pub const fn is_character_initiative(self, include_technique: bool) -> bool {
        match self {
            Self::Normal | Self::Elemental | Self::Burst => true,
            Self::Technique => include_technique,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ListenTo {
    Myself = 0,
    #[default]
    SameArea = 1,
    SamePlayer = 2,
    All = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DisposeReason {
    #[default]
    Generic = 0,
    EventCardPlayed = 1,
    ElementalTuning = 2,
    Discard = 3,
    Overflow = 4,
    EventCardPlayNoEffect = 5,
    EventCardDrawn = 6,
    EquipOverridden = 7,
    SelectedCardNotPlayed = 8,
    MasterDefeated = 9,
    UsageZero = 10,
    DurationZero = 11,
    Conflict = 12,
    ReplaceSupport = 13,
    ParentMoved = 14,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum HealKind {
    #[default]
    Normal = 0,
    Revive = 1,
    ImmuneDefeated = 2,
    Distribution = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum InsufficientDiceBehavior {
    #[default]
    SkipConsume = 0,
    SkipAction = 1,
    Throw = 2,
}

/// All 38 exact upstream `triggerOn` events (`0..38`), fitting in a single `u64` listener bitmask!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TriggerOn {
    #[default]
    Initiative = 0,
    // 10 Inline events
    OnCustomEventInline = 1,
    ModifyDamage0 = 2,
    ModifyDamage1 = 3,
    ModifyDamage2 = 4,
    ModifyDamage3 = 5,
    ModifyHeal0 = 6,
    ModifyHeal1 = 7,
    ModifyChangeVariable = 8,
    ModifyReaction = 9,
    ModifyZeroHealth = 10,
    // 27 Queued / Hook events
    OnRoundBegin = 11,
    OnRoundEnd = 12,
    ModifyRoll = 13,
    OnActionPhase = 14,
    OnEndPhase = 15,
    ReplaceAction = 16,
    OnBeforeAction = 17,
    ModifyAction0 = 18,
    ModifyAction1 = 19,
    ModifyAction2 = 20,
    ModifyAction3 = 21,
    ModifyAction4 = 22,
    OnAction = 23,
    OnBeforeUseSkill = 24,
    OnUseSkill = 25,
    OnBeforePlayCard = 26,
    OnPlayCard = 27,
    OnDeclareEnd = 28,
    OnSwitchActive = 29,
    OnReaction = 30,
    OnGenerateDice = 31,
    OnChangeVariable = 32,
    OnSelectCard = 33,
    OnSelectOption = 34,
    OnAdventure = 35,
    OnDamageOrHeal = 36,
    OnEnter = 37,
    OnDispose = 38,
    OnEntrySettled = 39,
    OnCustomEvent = 40,
}

impl TriggerOn {
    #[inline(always)]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u8)
    }

    #[inline(always)]
    pub const fn is_inline(self) -> bool {
        let v = self as u8;
        v >= 1 && v <= 10
    }
}

pub const MODIFY_ACTION_BITS: u64 = TriggerOn::ModifyAction0.bit()
    | TriggerOn::ModifyAction1.bit()
    | TriggerOn::ModifyAction2.bit()
    | TriggerOn::ModifyAction3.bit()
    | TriggerOn::ModifyAction4.bit();

/// All 63 high-level GTS trigger event predicates (`packages/core/src/runtime/skill.ts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DetailedEvent {
    #[default]
    Raw = 0,
    Roll = 1,
    AddDice = 2,
    DeductElementDice = 3,
    DeductOmniDice = 4,
    DeductOmniDiceSwitch = 5,
    DeductOmniDiceCard = 6,
    DeductAllDiceCard = 7,
    DeductVoidDiceSkill = 8,
    DeductElementDiceSkill = 9,
    DeductOmniDiceSkill = 10,
    DeductOmniDiceTechnique = 11,
    BeforeFastSwitch = 12,
    ModifySkillDamageType = 13,
    IncreaseDamage = 14,
    IncreaseSkillDamage = 15,
    IncreaseTechniqueDamage = 16,
    MultiplySkillDamage = 17,
    IncreaseDamaged = 18,
    MultiplyDamaged = 19,
    DecreaseDamaged = 20,
    CancelHealed = 21,
    DecreaseHealed = 22,
    BeforeDefeated = 23,
    RoundBegin = 24,
    RoundEnd = 25,
    ActionPhase = 26,
    EndPhase = 27,
    BeforeAction = 28,
    ReplaceActionBySkill = 29,
    Action = 30,
    PlayCard = 31,
    BeforeSkill = 32,
    BeforeTechnique = 33,
    UseSkill = 34,
    UseTechnique = 35,
    UseSkillOrTechnique = 36,
    DeclareEnd = 37,
    SwitchActive = 38,
    Discard = 39,
    DiscardOrTuneCard = 40,
    SelfDiscard = 41,
    DealDamage = 42,
    SkillDamage = 43,
    Damaged = 44,
    Healed = 45,
    DamagedOrHealed = 46,
    ModifyReaction = 47,
    Reaction = 48,
    DealReaction = 49,
    SelfEnter = 50,
    EntityEnter = 51,
    SelfDispose = 52,
    EntityDispose = 53,
    Defeated = 54,
    GenerateDice = 55,
    CancelConsumeNightsoul = 56,
    ConsumeNightsoul = 57,
    GainNightsoul = 58,
    ConsumeUsage = 59,
    GainUsage = 60,
    ConsumeEffect = 61,
    GainEffect = 62,
    SelectCard = 63,
    SelectOption = 64,
    Adventure = 65,
    SelfActivated = 66,
    SelfHandCardInserted = 67,
    HandCardInserted = 68,
    DrawCard = 69,
    CustomEvent = 70,
}

/// Exact upstream variable recreate behavior (`packages/core/src/utils.ts:getInsertedStateVariables`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RecreateBehavior {
    /// v3.5.0+ default: `takeMax(initialValue, oldValue)`.
    #[default]
    Default,
    Overwrite,
    Keep,
    TakeMax,
    Append {
        limit: i32,
        value: i32,
    },
}

/// Exact upstream `VariableConfig` per entity definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VarConfig {
    pub var_id: VarId,
    pub initial: i32,
    pub lower: i32,
    pub upper: i32,
    pub recreate: RecreateBehavior,
}

/// Multi-requirement exact dice cost (`requiredCost` in upstream `InitiativeSkillConfig`).
/// Supports arbitrary combinations of Void, Basic Elements (1..=7), Aligned(8), Energy(9), Legend(10), SpecialEnergy(11).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ExactCost {
    /// Counts indexed by `DiceKind as usize` (`0..12`).
    pub counts: [u8; 12],
}

impl ExactCost {
    pub const ZERO: Self = Self { counts: [0; 12] };

    pub const fn from_pairs(pairs: &[(u8, u8)]) -> Self {
        let mut counts = [0u8; 12];
        let mut i = 0;
        while i < pairs.len() {
            let (k, v) = pairs[i];
            if (k as usize) < 12 {
                counts[k as usize] = counts[k as usize].saturating_add(v);
            }
            i += 1;
        }
        Self { counts }
    }

    #[inline(always)]
    pub const fn dice_total(&self) -> u8 {
        let mut s = 0u8;
        let mut i = 0;
        while i <= 8 {
            s = s.saturating_add(self.counts[i]);
            i += 1;
        }
        s
    }

    #[inline(always)]
    pub const fn total_all(&self) -> u8 {
        let mut s = 0u8;
        let mut i = 0;
        while i < 12 {
            s = s.saturating_add(self.counts[i]);
            i += 1;
        }
        s
    }

    #[inline(always)]
    pub fn add(&mut self, kind: DiceKind, n: u8) {
        self.counts[kind as usize] = self.counts[kind as usize].saturating_add(n);
    }

    /// Exact upstream `appendCost(cost, priority, count)` (`utils.ts:932-945`).
    #[inline]
    pub fn append_cost(&mut self, n: u8) {
        const ORDER: [usize; 9] = [8, 1, 2, 3, 4, 5, 6, 7, 0];
        for &idx in &ORDER {
            if self.counts[idx] > 0 {
                self.counts[idx] = self.counts[idx].saturating_add(n);
                return;
            }
        }
        self.counts[DiceKind::OmniOrAligned as usize] =
            self.counts[DiceKind::OmniOrAligned as usize].saturating_add(n);
    }

    /// Upstream `deductVoidCost(n)` (only deducts `Void`).
    #[inline(always)]
    pub fn deduct_void(&mut self, n: u8) -> u8 {
        let take = self.counts[DiceKind::Void as usize].min(n);
        self.counts[DiceKind::Void as usize] -= take;
        take
    }

    /// Upstream `deductElementCost(elem, n)`: tries `[elem, Void]`.
    #[inline]
    pub fn deduct_elem(&mut self, elem: DiceKind, mut n: u8) -> u8 {
        let mut deducted = 0u8;
        let take_e = self.counts[elem as usize].min(n);
        self.counts[elem as usize] -= take_e;
        n -= take_e;
        deducted += take_e;
        if n > 0 && elem != DiceKind::Void {
            let take_v = self.counts[DiceKind::Void as usize].min(n);
            self.counts[DiceKind::Void as usize] -= take_v;
            deducted += take_v;
        }
        deducted
    }

    /// Upstream `deductOmniCost(n)`: priority `[Aligned(8), Cryo(1)..=Dendro(7), Void(0)]`.
    #[inline]
    pub fn deduct_omni(&mut self, mut n: u8) -> u8 {
        const ORDER: [usize; 9] = [8, 1, 2, 3, 4, 5, 6, 7, 0];
        let mut deducted = 0u8;
        for &idx in &ORDER {
            if n == 0 {
                break;
            }
            let take = self.counts[idx].min(n);
            self.counts[idx] -= take;
            n -= take;
            deducted += take;
        }
        deducted
    }

    /// Upstream `deductAllDiceCost()`: clears `0..=8` (keeps Energy/Legend/SpecialEnergy).
    #[inline]
    pub fn deduct_all_dice(&mut self) -> u8 {
        let mut deducted = 0u8;
        for c in &mut self.counts[0..=8] {
            deducted = deducted.saturating_add(*c);
            *c = 0;
        }
        deducted
    }
}

/// All 52 unique tags across GI v7.3.0 packed into a single 128-bit bitmask (76 bits headroom!).
pub mod tag_bit {
    pub const ABYSS: u128 = 1 << 0;
    pub const ACTION: u128 = 1 << 1;
    pub const ADVENTURE_SPOT: u128 = 1 << 2;
    pub const ALLY: u128 = 1 << 3;
    pub const ANEMO: u128 = 1 << 4;
    pub const ARTIFACT: u128 = 1 << 5;
    pub const BARRIER: u128 = 1 << 6;
    pub const BLESSING: u128 = 1 << 7;
    pub const BOND_OF_LIFE: u128 = 1 << 8;
    pub const BOW: u128 = 1 << 9;
    pub const CALAMITY: u128 = 1 << 10;
    pub const CATALYST: u128 = 1 << 11;
    pub const CLAYMORE: u128 = 1 << 12;
    pub const CONDUCTIVE: u128 = 1 << 13;
    pub const CRYO: u128 = 1 << 14;
    pub const DENDRO: u128 = 1 << 15;
    pub const DISABLE_SKILL: u128 = 1 << 16;
    pub const ELECTRO: u128 = 1 << 17;
    pub const EREMITE: u128 = 1 << 18;
    pub const EVENT_EFFECTLESS: u128 = 1 << 19;
    pub const FATUI: u128 = 1 << 20;
    pub const FONTAINE: u128 = 1 << 21;
    pub const FOOD: u128 = 1 << 22;
    pub const GEO: u128 = 1 << 23;
    pub const HEXENZIRKEL: u128 = 1 << 24;
    pub const HILICHURL: u128 = 1 << 25;
    pub const HYDRO: u128 = 1 << 26;
    pub const IMMUNE_CONTROL: u128 = 1 << 27;
    pub const INAZUMA: u128 = 1 << 28;
    pub const ITEM: u128 = 1 << 29;
    pub const LEGEND: u128 = 1 << 30;
    pub const LIYUE: u128 = 1 << 31;
    pub const MONDSTADT: u128 = 1 << 32;
    pub const MONSTER: u128 = 1 << 33;
    pub const NATLAN: u128 = 1 << 34;
    pub const NIGHTSOULS_BLESSING: u128 = 1 << 35;
    pub const NODKRAI: u128 = 1 << 36;
    pub const NORMAL_AS_PLUNGING: u128 = 1 << 37;
    pub const OUSIA: u128 = 1 << 38;
    pub const PLACE: u128 = 1 << 39;
    pub const PNEUMA: u128 = 1 << 40;
    pub const POLE: u128 = 1 << 41;
    pub const PREPARING_SKILL: u128 = 1 << 42;
    pub const PYRO: u128 = 1 << 43;
    pub const RESONANCE: u128 = 1 << 44;
    pub const SACREAD: u128 = 1 << 45;
    pub const SHIELD: u128 = 1 << 46;
    pub const SUMERU: u128 = 1 << 47;
    pub const SWORD: u128 = 1 << 48;
    pub const TALENT: u128 = 1 << 49;
    pub const TECHNIQUE: u128 = 1 << 50;
    pub const WEAPON: u128 = 1 << 51;

    pub const ELEMENT_MASK: u128 = CRYO | HYDRO | PYRO | ELECTRO | ANEMO | GEO | DENDRO;
    pub const WEAPON_MASK: u128 = BOW | CATALYST | CLAYMORE | POLE | SWORD;
    pub const EQUIP_SLOT_MASK: u128 = WEAPON | ARTIFACT | TALENT | TECHNIQUE;
    pub const SUPPORT_KIND_MASK: u128 = PLACE | ALLY | ITEM;

    #[inline(always)]
    pub const fn element_from_tags(tags: u128) -> super::DiceKind {
        if (tags & CRYO) != 0 {
            super::DiceKind::Cryo
        } else if (tags & HYDRO) != 0 {
            super::DiceKind::Hydro
        } else if (tags & PYRO) != 0 {
            super::DiceKind::Pyro
        } else if (tags & ELECTRO) != 0 {
            super::DiceKind::Electro
        } else if (tags & ANEMO) != 0 {
            super::DiceKind::Anemo
        } else if (tags & GEO) != 0 {
            super::DiceKind::Geo
        } else if (tags & DENDRO) != 0 {
            super::DiceKind::Dendro
        } else {
            super::DiceKind::Void
        }
    }
}

/// The 17 universal mechanic IDs from upstream `commons.gts` (matching `packages/core/src/`).
pub mod common_id {
    pub const FROZEN: u32 = 106;
    pub const CRYSTALLIZE: u32 = 111;
    pub const BURNING_FLAME: u32 = 115;
    pub const DENDRO_CORE: u32 = 116;
    pub const CATALYZING_FIELD: u32 = 117;
    pub const BOND_OF_LIFE: u32 = 122;
    pub const ADVENTURE_COMPLETED: u32 = 171;
    pub const COST_INCREASE: u32 = 201;
    pub const COST_REDUCTION: u32 = 202;
    pub const SHIELD_STATUS: u32 = 203;
    pub const CONDUCTIVE: u32 = 204;
    pub const THUNDERCLOUD: u32 = 205;
    pub const EMPOWERMENT: u32 = 206;
    pub const NO_TUNING_ALLOWED: u32 = 207;
    pub const INEFFECTIVE_WHEN_PLAYED: u32 = 208;
    pub const LUNAR_SYMPHONY: u32 = 211;
    pub const SATIATED: u32 = 303300;
}

/// Wire-derived Arcane Legend location constraint for opponent's hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OppLegendHint {
    #[default]
    Unconstrained,
    OnlyHandSlot(usize),
    Impossible,
}
