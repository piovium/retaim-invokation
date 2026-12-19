// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Compact runtime value & method bridge (`HVal`) used by AOT-compiled GTS filters
// and NativeHooks (`generated/filters.rs`, `generated/hooks_*.rs`).
// Hot-path builtins (1,443), FastOps (1,309), and `$` queries (391) bypass `HVal` completely.

use super::context::{CurrentEvent, EngineCtx};
use super::defs::*;
use super::events::*;
use super::generated::meta::*;
use super::primitives::*;
use super::query_rt::*;
use super::types::*;

/// Dynamic runtime value for the 22% complex GTS NativeHooks & dynamic filter expressions.
/// Primitives (`Null`, `Bool`, `Int`, `Uid`, `Def`, `Str`, `Player`, `Ext`, `Vars`) never allocate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum HVal {
    #[default]
    Null,
    Bool(bool),
    Int(i32),
    Uid(Uid),
    /// Entity handle paired with its snapshot `DefIdx` at event capture time (e.g. PlayCard/Action
    /// before `transformDefinition` mutates the live entity's definition).
    UidSnap(Uid, DefIdx),
    /// Official definition ID (`u32`) for a character, entity, or skill.
    Def(u32),
    Str(&'static str),
    Player(u8),
    /// Reference to the current skill's `EventArg`.
    Event,
    /// Reference to the `variables` object of an entity (`Uid`).
    Vars(Uid),
    /// Reference to an extension state (`ext_idx`).
    Ext(u8),
    /// Reference to an entity's `definition` object (`def_id`, `is_char`).
    DefObj(u32, bool),
    /// Reference to a player's dice list or array/set of values.
    List(Vec<HVal>),
    /// Dynamic key-value object literal (e.g. `{ usage: 2 }` or `{ count: 1 }`).
    Obj(Vec<(&'static str, HVal)>),
}

impl HVal {
    #[inline]
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Int(n) => *n != 0,
            Self::Uid(u) | Self::UidSnap(u, _) => u.is_some(),
            Self::Def(d) => *d != 0,
            Self::Str(s) => !s.is_empty(),
            Self::Player(_) | Self::Event | Self::Vars(_) | Self::Ext(_) | Self::DefObj(_, _) => {
                true
            }
            Self::List(_) | Self::Obj(_) => true,
        }
    }

    #[inline]
    pub fn as_i32(&self) -> i32 {
        match self {
            Self::Int(n) => *n,
            Self::Bool(b) => i32::from(*b),
            Self::Def(d) => *d as i32,
            Self::Uid(u) | Self::UidSnap(u, _) => i32::from(u.0),
            Self::Player(w) => i32::from(*w),
            Self::Str(s) => s.parse::<i32>().unwrap_or(0),
            _ => 0,
        }
    }

    #[inline]
    pub fn as_u32(&self) -> u32 {
        match self {
            Self::Def(d) => *d,
            Self::Int(n) => *n as u32,
            Self::Uid(u) | Self::UidSnap(u, _) => u32::from(u.0),
            Self::DefObj(d, _) => *d,
            _ => 0,
        }
    }

    #[inline]
    pub fn as_uid(&self) -> Option<Uid> {
        match self {
            Self::Uid(u) | Self::UidSnap(u, _) if u.is_some() => Some(*u),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Str(s) => s,
            _ => "",
        }
    }

    #[inline]
    pub fn from_entity_list(list: &EntityList) -> Self {
        Self::List(list.iter().map(|&u| Self::Uid(u)).collect())
    }

    pub fn to_uids(&self) -> Vec<Uid> {
        match self {
            Self::Uid(u) | Self::UidSnap(u, _) if u.is_some() => vec![*u],
            Self::List(items) => items.iter().filter_map(|v| v.as_uid()).collect(),
            _ => Vec::new(),
        }
    }

    pub fn to_def_ids(&self) -> Vec<u32> {
        match self {
            Self::Def(d) => vec![*d],
            Self::Int(n) if *n > 0 => vec![*n as u32],
            Self::DefObj(d, _) => vec![*d],
            Self::List(items) => items
                .iter()
                .map(|v| v.as_u32())
                .filter(|&d| d > 0)
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn js_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Def(a), Self::Def(b)) => a == b,
            (Self::Int(a), Self::Def(b)) => *a >= 0 && (*a as u32) == *b,
            (Self::Def(a), Self::Int(b)) => *b >= 0 && *a == (*b as u32),
            (Self::Uid(a) | Self::UidSnap(a, _), Self::Uid(b) | Self::UidSnap(b, _)) => a == b,
            (Self::Uid(a) | Self::UidSnap(a, _), Self::Int(b)) => i32::from(a.0) == *b,
            (Self::Int(a), Self::Uid(b) | Self::UidSnap(b, _)) => *a == i32::from(b.0),
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Player(a), Self::Player(b)) => a == b,
            (Self::Player(a), Self::Int(b)) => i32::from(*a) == *b,
            (Self::Int(a), Self::Player(b)) => *a == i32::from(*b),
            (Self::DefObj(a, _), Self::DefObj(b, _)) => a == b,
            (Self::DefObj(a, _), Self::Def(b)) => a == b,
            (Self::Def(a), Self::DefObj(b, _)) => a == b,
            (Self::DefObj(a, _), Self::Int(b)) => *b >= 0 && *a == (*b as u32),
            (Self::Int(a), Self::DefObj(b, _)) => *a >= 0 && (*a as u32) == *b,
            (Self::Bool(a), Self::Int(b)) => i32::from(*a) == *b,
            (Self::Int(a), Self::Bool(b)) => *a == i32::from(*b),
            _ => false,
        }
    }

    pub fn get_obj_field(&self, key: &str) -> Option<&HVal> {
        if let Self::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
}

/// Convert `tag_bit` bitmask to upstream tag string list.
pub fn tags_to_hval_list(tags: u64) -> HVal {
    const ALL_TAGS: &[(u64, &str)] = &[
        (tag_bit::ABYSS, "abyss"),
        (tag_bit::ACTION, "action"),
        (tag_bit::ADVENTURE_SPOT, "adventureSpot"),
        (tag_bit::ALLY, "ally"),
        (tag_bit::ANEMO, "anemo"),
        (tag_bit::ARTIFACT, "artifact"),
        (tag_bit::BARRIER, "barrier"),
        (tag_bit::BLESSING, "blessing"),
        (tag_bit::BOND_OF_LIFE, "bondOfLife"),
        (tag_bit::BOW, "bow"),
        (tag_bit::CALAMITY, "calamity"),
        (tag_bit::CATALYST, "catalyst"),
        (tag_bit::CLAYMORE, "claymore"),
        (tag_bit::CONDUCTIVE, "conductive"),
        (tag_bit::CRYO, "cryo"),
        (tag_bit::DENDRO, "dendro"),
        (tag_bit::DISABLE_SKILL, "disableSkill"),
        (tag_bit::ELECTRO, "electro"),
        (tag_bit::EREMITE, "eremite"),
        (tag_bit::EVENT_EFFECTLESS, "eventEffectless"),
        (tag_bit::FATUI, "fatui"),
        (tag_bit::FONTAINE, "fontaine"),
        (tag_bit::FOOD, "food"),
        (tag_bit::GEO, "geo"),
        (tag_bit::HEXENZIRKEL, "hexenzirkel"),
        (tag_bit::HILICHURL, "hilichurl"),
        (tag_bit::HYDRO, "hydro"),
        (tag_bit::IMMUNE_CONTROL, "immuneControl"),
        (tag_bit::INAZUMA, "inazuma"),
        (tag_bit::ITEM, "item"),
        (tag_bit::LEGEND, "legend"),
        (tag_bit::LIYUE, "liyue"),
        (tag_bit::MONDSTADT, "mondstadt"),
        (tag_bit::MONSTER, "monster"),
        (tag_bit::NATLAN, "natlan"),
        (tag_bit::NIGHTSOULS_BLESSING, "nightsoulsBlessing"),
        (tag_bit::NODKRAI, "nodkrai"),
        (tag_bit::NORMAL_AS_PLUNGING, "normalAsPlunging"),
        (tag_bit::OUSIA, "ousia"),
        (tag_bit::PLACE, "place"),
        (tag_bit::PNEUMA, "pneuma"),
        (tag_bit::POLE, "pole"),
        (tag_bit::PREPARING_SKILL, "preparingSkill"),
        (tag_bit::PYRO, "pyro"),
        (tag_bit::RESONANCE, "resonance"),
        (tag_bit::SACREAD, "sacread"),
        (tag_bit::SHIELD, "shield"),
        (tag_bit::SUMERU, "sumeru"),
        (tag_bit::SWORD, "sword"),
        (tag_bit::TALENT, "talent"),
        (tag_bit::TECHNIQUE, "technique"),
        (tag_bit::WEAPON, "weapon"),
    ];
    let mut out = Vec::new();
    for &(bit, name) in ALL_TAGS {
        if (tags & bit) != 0 {
            out.push(HVal::Str(name));
        }
    }
    HVal::List(out)
}

pub fn tag_str_to_bit(s: &str) -> u64 {
    match s {
        "abyss" => tag_bit::ABYSS,
        "action" => tag_bit::ACTION,
        "adventureSpot" => tag_bit::ADVENTURE_SPOT,
        "ally" => tag_bit::ALLY,
        "anemo" => tag_bit::ANEMO,
        "artifact" => tag_bit::ARTIFACT,
        "barrier" => tag_bit::BARRIER,
        "blessing" => tag_bit::BLESSING,
        "bondOfLife" => tag_bit::BOND_OF_LIFE,
        "bow" => tag_bit::BOW,
        "calamity" => tag_bit::CALAMITY,
        "catalyst" => tag_bit::CATALYST,
        "claymore" => tag_bit::CLAYMORE,
        "conductive" => tag_bit::CONDUCTIVE,
        "cryo" => tag_bit::CRYO,
        "dendro" => tag_bit::DENDRO,
        "disableSkill" => tag_bit::DISABLE_SKILL,
        "electro" => tag_bit::ELECTRO,
        "eremite" => tag_bit::EREMITE,
        "eventEffectless" => tag_bit::EVENT_EFFECTLESS,
        "fatui" => tag_bit::FATUI,
        "fontaine" => tag_bit::FONTAINE,
        "food" => tag_bit::FOOD,
        "geo" => tag_bit::GEO,
        "hexenzirkel" => tag_bit::HEXENZIRKEL,
        "hilichurl" => tag_bit::HILICHURL,
        "hydro" => tag_bit::HYDRO,
        "immuneControl" => tag_bit::IMMUNE_CONTROL,
        "inazuma" => tag_bit::INAZUMA,
        "item" => tag_bit::ITEM,
        "legend" => tag_bit::LEGEND,
        "liyue" => tag_bit::LIYUE,
        "mondstadt" => tag_bit::MONDSTADT,
        "monster" => tag_bit::MONSTER,
        "natlan" => tag_bit::NATLAN,
        "nightsoulsBlessing" => tag_bit::NIGHTSOULS_BLESSING,
        "nodkrai" => tag_bit::NODKRAI,
        "normalAsPlunging" => tag_bit::NORMAL_AS_PLUNGING,
        "ousia" => tag_bit::OUSIA,
        "place" => tag_bit::PLACE,
        "pneuma" => tag_bit::PNEUMA,
        "pole" => tag_bit::POLE,
        "preparingSkill" => tag_bit::PREPARING_SKILL,
        "pyro" => tag_bit::PYRO,
        "resonance" => tag_bit::RESONANCE,
        "sacread" => tag_bit::SACREAD,
        "shield" => tag_bit::SHIELD,
        "sumeru" => tag_bit::SUMERU,
        "sword" => tag_bit::SWORD,
        "talent" => tag_bit::TALENT,
        "technique" => tag_bit::TECHNIQUE,
        "weapon" => tag_bit::WEAPON,
        _ => 0,
    }
}

pub fn entity_kind_to_str(kind: EntityKind) -> &'static str {
    match kind {
        EntityKind::Character => "character",
        EntityKind::Equipment => "equipment",
        EntityKind::Status => "status",
        EntityKind::CombatStatus => "combatStatus",
        EntityKind::Summon => "summon",
        EntityKind::Support => "support",
        EntityKind::EventCard => "eventCard",
        EntityKind::Attachment => "attachment",
        EntityKind::Extension => "extension",
    }
}

pub fn area_kind_to_str(kind: AreaKind) -> &'static str {
    match kind {
        AreaKind::Characters => "characters",
        AreaKind::CombatStatuses => "combatStatuses",
        AreaKind::Summons => "summons",
        AreaKind::Supports => "supports",
        AreaKind::Hands => "hands",
        AreaKind::Pile => "pile",
        AreaKind::RemovedEntities => "removedEntities",
        AreaKind::Extensions => "extension",
    }
}

pub fn skill_kind_to_str(kind: SkillKind) -> &'static str {
    match kind {
        SkillKind::Normal => "normal",
        SkillKind::Elemental => "elemental",
        SkillKind::Burst => "burst",
        SkillKind::Technique => "technique",
        SkillKind::PlayCard => "playCard",
        SkillKind::Passive => "passive",
        SkillKind::Triggered => "triggered",
    }
}

/// Read property `prop` from any `HVal` given `EngineCtx`.
pub fn h_get_prop(ctx: &EngineCtx<'_>, obj: &HVal, prop: &str) -> HVal {
    match obj {
        HVal::Null => HVal::Null,
        HVal::List(items) => match prop {
            "length" | "size" => HVal::Int(items.len() as i32),
            _ => {
                if let Ok(idx) = prop.parse::<usize>() {
                    items.get(idx).cloned().unwrap_or(HVal::Null)
                } else {
                    HVal::Null
                }
            }
        },
        HVal::Obj(pairs) => pairs
            .iter()
            .find(|(k, _)| *k == prop)
            .map_or(HVal::Null, |(_, v)| v.clone()),
        HVal::Vars(uid) => {
            if let Some(vid) = ctx.reg.find_var_id(prop) {
                match get_var_raw(ctx.reg, ctx.state, *uid, vid) {
                    Some(v) => HVal::Int(v),
                    None => HVal::Null,
                }
            } else {
                HVal::Null
            }
        }
        HVal::DefObj(def_id, is_char) => {
            if *is_char {
                if let Some(didx) = ctx.reg.find_char(*def_id) {
                    let cd = &ctx.reg.characters[didx as usize];
                    match prop {
                        "id" => HVal::Def(cd.official_id),
                        "type" => HVal::Str("character"),
                        "tags" => tags_to_hval_list(cd.tags),
                        "maxHealth" => HVal::Int(cd.max_health),
                        "maxEnergy" => HVal::Int(cd.max_energy),
                        "varConfigs" => HVal::Obj(
                            cd.var_configs
                                .iter()
                                .map(|vc| {
                                    (
                                        ctx.reg.var_names[vc.var_id as usize],
                                        HVal::Obj(vec![
                                            ("initialValue", HVal::Int(vc.initial)),
                                            ("lowerBound", HVal::Int(vc.lower)),
                                            ("upperBound", HVal::Int(vc.upper)),
                                        ]),
                                    )
                                })
                                .collect(),
                        ),
                        _ => HVal::Null,
                    }
                } else {
                    HVal::Null
                }
            } else if let Some(didx) = ctx.reg.find_entity(*def_id) {
                let ed = &ctx.reg.entities[didx as usize];
                match prop {
                    "id" => HVal::Def(ed.official_id),
                    "type" => HVal::Str(entity_kind_to_str(ed.kind)),
                    "tags" => tags_to_hval_list(ed.tags),
                    "obtainable" => HVal::Bool((ed.flags & ent_flag::OBTAINABLE) != 0),
                    "varConfigs" => HVal::Obj(
                        ed.var_configs
                            .iter()
                            .map(|vc| {
                                (
                                    ctx.reg.var_names[vc.var_id as usize],
                                    HVal::Obj(vec![
                                        ("initialValue", HVal::Int(vc.initial)),
                                        ("lowerBound", HVal::Int(vc.lower)),
                                        ("upperBound", HVal::Int(vc.upper)),
                                    ]),
                                )
                            })
                            .collect(),
                    ),
                    _ => HVal::Null,
                }
            } else {
                // Could be a SkillDef official_id
                match prop {
                    "id" => HVal::Def(*def_id),
                    "skillType" => {
                        if let Some(sidx) = ctx.reg.find_skill(*def_id, 0) {
                            HVal::Str(skill_kind_to_str(ctx.reg.skills[sidx as usize].skill_kind))
                        } else {
                            HVal::Null
                        }
                    }
                    "initiativeSkillConfig" => {
                        if let Some(sidx) = ctx.reg.find_skill(*def_id, 0)
                            && let Some(ic) = ctx.reg.skills[sidx as usize].init_cfg
                        {
                            HVal::Obj(vec![
                                (
                                    "computed$costSize",
                                    HVal::Int(i32::from(ic.required_cost.total_all())),
                                ),
                                (
                                    "computed$diceCostSize",
                                    HVal::Int(i32::from(ic.required_cost.dice_total())),
                                ),
                            ])
                        } else {
                            HVal::Null
                        }
                    }
                    _ => HVal::Null,
                }
            }
        }
        HVal::Def(def_id) => {
            // CardDefinition / CharacterDefinition passed directly as Def(id)
            if let Some(didx) = ctx.reg.find_entity(*def_id) {
                let ed = &ctx.reg.entities[didx as usize];
                match prop {
                    "id" => HVal::Def(ed.official_id),
                    "type" => HVal::Str(entity_kind_to_str(ed.kind)),
                    "tags" => tags_to_hval_list(ed.tags),
                    "obtainable" => HVal::Bool((ed.flags & ent_flag::OBTAINABLE) != 0),
                    "varConfigs" => HVal::Obj(
                        ed.var_configs
                            .iter()
                            .map(|vc| {
                                (
                                    ctx.reg.var_names[vc.var_id as usize],
                                    HVal::Obj(vec![
                                        ("initialValue", HVal::Int(vc.initial)),
                                        ("lowerBound", HVal::Int(vc.lower)),
                                        ("upperBound", HVal::Int(vc.upper)),
                                    ]),
                                )
                            })
                            .collect(),
                    ),
                    _ => HVal::Null,
                }
            } else if let Some(didx) = ctx.reg.find_char(*def_id) {
                let cd = &ctx.reg.characters[didx as usize];
                match prop {
                    "id" => HVal::Def(cd.official_id),
                    "type" => HVal::Str("character"),
                    "tags" => tags_to_hval_list(cd.tags),
                    "maxHealth" => HVal::Int(cd.max_health),
                    "maxEnergy" => HVal::Int(cd.max_energy),
                    _ => HVal::Null,
                }
            } else {
                match prop {
                    "id" => HVal::Def(*def_id),
                    _ => HVal::Null,
                }
            }
        }
        HVal::UidSnap(uid, snap_def) => {
            let ed = &ctx.reg.entities[*snap_def as usize];
            match prop {
                "definition" => HVal::DefObj(ed.official_id, false),
                "tags" => tags_to_hval_list(ed.tags),
                "type" => HVal::Str(entity_kind_to_str(ed.kind)),
                _ => h_get_prop(ctx, &HVal::Uid(*uid), prop),
            }
        }
        HVal::Uid(uid) => {
            let Some(info) = find_entity_info(ctx.reg, ctx.state, *uid) else {
                // Also check removed_entities for disposed cards/entities
                for (who, p) in ctx.state.players.iter().enumerate() {
                    if let Some(rm) = p.removed_entities.iter().find(|r| r.uid == *uid) {
                        let ed = &ctx.reg.entities[rm.def_idx as usize];
                        return match prop {
                            "id" => HVal::Uid(*uid),
                            "who" => HVal::Int(who as i32),
                            "where" => HVal::Str(if who as u8 == ctx.self_who {
                                "my"
                            } else {
                                "opp"
                            }),
                            "definition" => HVal::DefObj(ed.official_id, false),
                            "variables" => HVal::Vars(*uid),
                            "tags" => tags_to_hval_list(ed.tags),
                            "type" => HVal::Str(entity_kind_to_str(ed.kind)),
                            "area" => HVal::Obj(vec![
                                ("who", HVal::Int(who as i32)),
                                ("type", HVal::Str("removedEntities")),
                            ]),
                            _ => HVal::Null,
                        };
                    }
                }
                return HVal::Null;
            };
            let is_char = info.kind == EntityKind::Character;
            let off_id = if is_char {
                ctx.reg.characters[info.def_idx as usize].official_id
            } else {
                ctx.reg.entities[info.def_idx as usize].official_id
            };
            match prop {
                "id" => HVal::Uid(*uid),
                "who" => HVal::Int(i32::from(info.area.who)),
                "where" => HVal::Str(if info.area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "definition" => HVal::DefObj(off_id, is_char),
                "variables" => HVal::Vars(*uid),
                "tags" => tags_to_hval_list(info.tags),
                "type" => HVal::Str(entity_kind_to_str(info.kind)),
                "master" => {
                    if info.area.host_uid.is_some() {
                        HVal::Uid(info.area.host_uid)
                    } else {
                        HVal::Null
                    }
                }
                "area" => HVal::Obj(vec![
                    ("who", HVal::Int(i32::from(info.area.who))),
                    ("type", HVal::Str(area_kind_to_str(info.area.kind))),
                    ("characterId", HVal::Uid(info.area.host_uid)),
                    ("cardId", HVal::Uid(info.area.host_uid)),
                ]),
                "health" => HVal::Int(ctx.var_get(*uid, VAR_HEALTH)),
                "maxHealth" => HVal::Int(ctx.var_get(*uid, VAR_MAXHEALTH)),
                "energy" => HVal::Int(ctx.var_get(*uid, VAR_ENERGY)),
                "maxEnergy" => HVal::Int(ctx.var_get(*uid, VAR_MAXENERGY)),
                "alive" => HVal::Bool(info.alive),
                "aura" => HVal::Int(ctx.var_get(*uid, VAR_AURA)),
                "injury" => {
                    let mh = ctx.var_get(*uid, VAR_MAXHEALTH);
                    let hp = ctx.var_get(*uid, VAR_HEALTH);
                    HVal::Int((mh - hp).max(0))
                }
                "entities" | "statuses" | "equipments" => {
                    if is_char {
                        let p = &ctx.state.players[info.area.who as usize];
                        if let Some(ch) = p.characters.iter().find(|c| c.uid == *uid) {
                            let items: Vec<HVal> = ch
                                .entities
                                .iter()
                                .filter(|e| match prop {
                                    "statuses" => {
                                        ctx.reg.entities[e.def_idx as usize].kind
                                            == EntityKind::Status
                                    }
                                    "equipments" => {
                                        ctx.reg.entities[e.def_idx as usize].kind
                                            == EntityKind::Equipment
                                    }
                                    _ => true,
                                })
                                .map(|e| HVal::Uid(e.uid))
                                .collect();
                            return HVal::List(items);
                        }
                    }
                    HVal::List(Vec::new())
                }
                "attachments" => {
                    let p = &ctx.state.players[info.area.who as usize];
                    let items: Vec<HVal> = p
                        .attachments
                        .iter()
                        .filter(|a| a.host_uid == *uid)
                        .map(|a| HVal::Uid(a.uid))
                        .collect();
                    HVal::List(items)
                }
                _ => {
                    // Fallback: direct variable read if entity has that var
                    if let Some(vid) = ctx.reg.find_var_id(prop)
                        && let Some(v) = get_var_raw(ctx.reg, ctx.state, *uid, vid)
                    {
                        return HVal::Int(v);
                    }
                    HVal::Null
                }
            }
        }
        HVal::Player(who) => {
            let p = &ctx.state.players[*who as usize];
            match prop {
                "who" => HVal::Int(i32::from(*who)),
                "active" => HVal::Uid(p.active_char_uid),
                "characters" => HVal::List(p.characters.iter().map(|c| HVal::Uid(c.uid)).collect()),
                "livingCharacters" => HVal::List(
                    p.characters
                        .iter()
                        .filter(|c| c.alive)
                        .map(|c| HVal::Uid(c.uid))
                        .collect(),
                ),
                "hands" => HVal::List(p.hands.iter().map(|c| HVal::Uid(c.uid)).collect()),
                "pile" => HVal::List(p.pile.iter().map(|c| HVal::Uid(c.uid)).collect()),
                "summons" => HVal::List(p.summons.iter().map(|s| HVal::Uid(s.uid)).collect()),
                "supports" => HVal::List(p.supports.iter().map(|s| HVal::Uid(s.uid)).collect()),
                "combatStatuses" => {
                    HVal::List(p.combat_statuses.iter().map(|c| HVal::Uid(c.uid)).collect())
                }
                "dice" => {
                    let sorted = p.dice.to_sorted_vec(p.useful_elem_mask(ctx.reg));
                    HVal::List(sorted.iter().map(|&d| HVal::Int(d as i32)).collect())
                }
                "declaredEnd" => HVal::Bool(p.declared_end),
                "hasDefeated" => HVal::Bool(p.has_defeated),
                "legendUsed" => HVal::Bool(p.legend_used),
                "canCharged" => HVal::Bool(p.can_charged),
                "defeatedSwitching" => HVal::Bool(p.defeated_switching),
                "skipNextTurn" => HVal::Bool(p.skip_next_turn),
                "initialPile" => HVal::List(
                    p.initial_pile_defs
                        .iter()
                        .map(|&d| HVal::DefObj(ctx.reg.entities[d as usize].official_id, false))
                        .collect(),
                ),
                _ => HVal::Null,
            }
        }
        HVal::Event => h_get_event_prop(ctx, prop),
        HVal::Ext(ext_idx) => h_get_ext_prop(ctx, *ext_idx, prop),
        _ => HVal::Null,
    }
}

/// Read property `prop` from the current `EngineCtx::event`.
pub fn h_get_event_prop(ctx: &EngineCtx<'_>, prop: &str) -> HVal {
    // Common targets accessor for Initiative skills / playCard
    if prop == "targets" {
        let mut out = Vec::with_capacity(ctx.target_len as usize);
        for &t in ctx.targets.iter().take(ctx.target_len as usize) {
            out.push(HVal::Uid(t));
        }
        return HVal::List(out);
    }
    if prop == "onTimeState" {
        return HVal::Obj(vec![(
            "players",
            HVal::List(vec![HVal::Player(0), HVal::Player(1)]),
        )]);
    }
    match &ctx.event {
        CurrentEvent::Inline(ev) => match ev {
            InlineEventArg::ModifyDamage {
                target_uid,
                target_area,
                via,
                dmg_type,
                base_value,
                increased,
                multiplied,
                divider,
                decreased,
                from_reaction,
                reaction,
                ..
            } => match prop {
                "target" | "character" => HVal::Uid(*target_uid),
                "source" => HVal::Uid(via.caller_uid),
                "type" => HVal::Int(*dmg_type as i32),
                "value" => HVal::Int(finalize_modified_damage(
                    *base_value,
                    *increased,
                    *multiplied,
                    *divider,
                    *decreased,
                )),
                "who" => HVal::Int(i32::from(via.caller_area.who)),
                "targetWho" => HVal::Int(i32::from(target_area.who)),
                "where" => HVal::Str(if target_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "here" => HVal::Str(if via.caller_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "reaction" => match reaction {
                    Some(r) => HVal::Int(*r as i32),
                    None => HVal::Null,
                },
                "fromReaction" => match from_reaction {
                    Some(r) => HVal::Int(*r as i32),
                    None => HVal::Null,
                },
                "damageInfo" => HVal::Event,
                "via" => HVal::Obj(vec![
                    ("caller", HVal::Uid(via.caller_uid)),
                    (
                        "definition",
                        HVal::DefObj(ctx.reg.skills[via.skill_idx as usize].official_id, false),
                    ),
                ]),
                _ => HVal::Null,
            },
            InlineEventArg::ModifyHeal {
                target_uid,
                target_area,
                via,
                kind,
                expected_value,
                value,
                cancelled,
            } => {
                let kind_str = match kind {
                    HealKind::Normal => "normal",
                    HealKind::Revive => "revive",
                    HealKind::ImmuneDefeated => "immuneDefeated",
                    HealKind::Distribution => "distribution",
                };
                match prop {
                    "target" => HVal::Uid(*target_uid),
                    "source" => HVal::Uid(via.caller_uid),
                    "value" => HVal::Int(*value),
                    "expectedValue" => HVal::Int(*expected_value),
                    "cancelled" => HVal::Bool(*cancelled),
                    "who" => HVal::Int(i32::from(via.caller_area.who)),
                    "targetWho" => HVal::Int(i32::from(target_area.who)),
                    "healKind" => HVal::Str(kind_str),
                    "healInfo" => HVal::Obj(vec![
                        ("healKind", HVal::Str(kind_str)),
                        ("expectedValue", HVal::Int(*expected_value)),
                        ("value", HVal::Int(*value)),
                    ]),
                    "damageInfo" => HVal::Event,
                    "via" => HVal::Obj(vec![
                        ("caller", HVal::Uid(via.caller_uid)),
                        (
                            "definition",
                            HVal::DefObj(
                                if via.skill_idx != INVALID_SKILL {
                                    ctx.reg.skills[via.skill_idx as usize].official_id
                                } else {
                                    0
                                },
                                false,
                            ),
                        ),
                    ]),
                    _ => HVal::Null,
                }
            }
            InlineEventArg::ModifyZeroHealth {
                target_uid,
                target_area,
                ..
            } => match prop {
                "target" => HVal::Uid(*target_uid),
                "who" | "targetWho" => HVal::Int(i32::from(target_area.who)),
                _ => HVal::Null,
            },
            InlineEventArg::ModifyChangeVariable {
                entity_uid,
                entity_area,
                old_value,
                new_value,
                diff_value,
                ..
            } => match prop {
                "entity" | "target" => HVal::Uid(*entity_uid),
                "who" => HVal::Int(i32::from(entity_area.who)),
                "oldValue" => HVal::Int(*old_value),
                "newValue" => HVal::Int(*new_value),
                "diffValue" => HVal::Int(*diff_value),
                "info" => HVal::Obj(vec![
                    ("entity", HVal::Uid(*entity_uid)),
                    ("oldValue", HVal::Int(*old_value)),
                    ("newValue", HVal::Int(*new_value)),
                    ("diffValue", HVal::Int(*diff_value)),
                ]),
                _ => HVal::Null,
            },
            InlineEventArg::ModifyReaction {
                target_uid,
                target_area,
                via,
                reaction,
                from_damage,
                ..
            } => match prop {
                "target" | "character" => HVal::Uid(*target_uid),
                "caller" => HVal::Uid(via.caller_uid),
                "type" | "reaction" => HVal::Int(*reaction as i32),
                "fromDamage" => HVal::Bool(*from_damage),
                "who" => HVal::Int(i32::from(target_area.who)),
                "viaWho" => HVal::Int(i32::from(via.caller_area.who)),
                "targetWho" => HVal::Int(i32::from(target_area.who)),
                "where" => HVal::Str(if target_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "here" => HVal::Str(if (target_area.who ^ 1) == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "reactionInfo" => HVal::Obj(vec![
                    ("type", HVal::Int(*reaction as i32)),
                    (
                        "fromDamage",
                        if *from_damage {
                            HVal::Obj(vec![
                                ("source", HVal::Uid(via.caller_uid)),
                                ("target", HVal::Uid(*target_uid)),
                            ])
                        } else {
                            HVal::Null
                        },
                    ),
                    ("target", HVal::Uid(*target_uid)),
                ]),
                _ => HVal::Null,
            },
            InlineEventArg::CustomInline {
                who,
                entity_uid,
                arg,
                ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "entity" | "caller" => HVal::Uid(*entity_uid),
                "target" => match arg {
                    CustomArgV2::DamageSet(d, _) => HVal::Uid(d.target_uid),
                    CustomArgV2::Uid(u) => HVal::Uid(*u),
                    _ => HVal::Uid(*entity_uid),
                },
                "arg" => custom_arg_to_hval(ctx, *arg),
                _ => HVal::Null,
            },
        },
        CurrentEvent::ModifyAction(a) => match prop {
            "who" => HVal::Int(i32::from(a.who)),
            "card" => HVal::Uid(a.card_or_skill_uid),
            "caller" => HVal::Uid(a.caller_uid),
            "target" => HVal::Uid(a.target_uid),
            "fast" => HVal::Bool(a.is_fast),
            "isCharged" => HVal::Bool(a.is_charged),
            "isPlunging" => HVal::Bool(a.is_plunging),
            "cost" => HVal::Int(i32::from(a.cost.dice_total())),
            "skill" => HVal::Obj(vec![
                ("caller", HVal::Uid(a.caller_uid)),
                (
                    "definition",
                    HVal::DefObj(
                        if a.skill_idx != INVALID_SKILL {
                            ctx.reg.skills[a.skill_idx as usize].official_id
                        } else {
                            0
                        },
                        false,
                    ),
                ),
            ]),
            "action" => HVal::Obj(vec![
                (
                    "type",
                    HVal::Str(match a.action_kind {
                        0 => "switchActive",
                        1 => "playCard",
                        2 => "useSkill",
                        3 => "useTechnique",
                        _ => "other",
                    }),
                ),
                (
                    "from",
                    if a.action_kind == 0 {
                        let f = ctx.state.players[a.who as usize].active_char_uid;
                        if f.is_some() {
                            HVal::Uid(f)
                        } else {
                            HVal::Null
                        }
                    } else {
                        HVal::Uid(a.caller_uid)
                    },
                ),
                ("to", HVal::Uid(a.target_uid)),
                (
                    "skill",
                    HVal::Obj(vec![
                        ("caller", HVal::Uid(a.caller_uid)),
                        (
                            "definition",
                            HVal::DefObj(
                                if a.skill_idx != INVALID_SKILL {
                                    ctx.reg.skills[a.skill_idx as usize].official_id
                                } else {
                                    0
                                },
                                false,
                            ),
                        ),
                    ]),
                ),
            ]),
            _ => HVal::Null,
        },
        CurrentEvent::ModifyRoll(r) => match prop {
            "who" => HVal::Int(i32::from(r.who)),
            "rerollCount" => HVal::Int(i32::from(r.reroll_count)),
            _ => HVal::Null,
        },
        CurrentEvent::Queued(q) => match q {
            QueuedEventV2::SimplePhase { who, .. } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "where" => HVal::Str(if *who == ctx.self_who { "my" } else { "opp" }),
                _ => HVal::Null,
            },
            QueuedEventV2::Action {
                who,
                action_kind,
                card_or_skill_uid,
                card_or_skill_def,
                skill_idx,
                is_fast,
                ..
            } => {
                let caller_val = if *action_kind == 1
                    && *card_or_skill_def != INVALID_DEF
                    && ctx.skill_ref.owner_kind == EntityKind::Extension
                {
                    HVal::UidSnap(*card_or_skill_uid, *card_or_skill_def)
                } else {
                    HVal::Uid(*card_or_skill_uid)
                };
                match prop {
                    "who" => HVal::Int(i32::from(*who)),
                    "fast" => HVal::Bool(*is_fast),
                    "card" => caller_val,
                    "action" => HVal::Obj(vec![
                        (
                            "type",
                            HVal::Str(match action_kind {
                                0 => "switchActive",
                                1 => "playCard",
                                2 => "useSkill",
                                3 => "useTechnique",
                                _ => "other",
                            }),
                        ),
                        (
                            "skill",
                            HVal::Obj(vec![
                                ("caller", caller_val),
                                (
                                    "definition",
                                    HVal::DefObj(
                                        if *skill_idx != INVALID_SKILL {
                                            ctx.reg.skills[*skill_idx as usize].official_id
                                        } else {
                                            0
                                        },
                                        false,
                                    ),
                                ),
                            ]),
                        ),
                    ]),
                    _ => HVal::Null,
                }
            }
            QueuedEventV2::UseSkill {
                who,
                via,
                target_uid,
                is_charged,
                is_plunging,
                ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "where" => HVal::Str(if *who == ctx.self_who { "my" } else { "opp" }),
                "caller" | "skillCaller" => HVal::Uid(via.caller_uid),
                "techniqueCaller" => HVal::Uid(via.caller_area.host_uid),
                "target" => HVal::Uid(*target_uid),
                "isCharged" => HVal::Bool(*is_charged),
                "isPlunging" => HVal::Bool(*is_plunging),
                "skill" => HVal::Obj(vec![
                    ("caller", HVal::Uid(via.caller_uid)),
                    (
                        "definition",
                        HVal::DefObj(ctx.reg.skills[via.skill_idx as usize].official_id, false),
                    ),
                ]),
                _ => HVal::Null,
            },
            QueuedEventV2::PlayCard {
                who,
                card_uid,
                card_def,
                target_uid,
                snapshot_dice_cost,
                ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "where" => HVal::Str(if *who == ctx.self_who { "my" } else { "opp" }),
                "card" => {
                    if *card_def != INVALID_DEF && ctx.skill_ref.owner_kind == EntityKind::Extension
                    {
                        HVal::UidSnap(*card_uid, *card_def)
                    } else {
                        HVal::Uid(*card_uid)
                    }
                }
                "target" => HVal::Uid(*target_uid),
                "originalCost" | "cost" => HVal::Int(i32::from(*snapshot_dice_cost)),
                _ => HVal::Null,
            },
            QueuedEventV2::SwitchActive {
                who,
                from_uid,
                to_uid,
                fast,
                from_reaction,
                ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "where" => HVal::Str(if *who == ctx.self_who { "my" } else { "opp" }),
                "from" => HVal::Uid(*from_uid),
                "to" => HVal::Uid(*to_uid),
                "fast" => HVal::Bool(*fast),
                "fromReaction" => HVal::Bool(from_reaction.is_some()),
                "switchInfo" => HVal::Obj(vec![
                    ("from", HVal::Uid(*from_uid)),
                    ("to", HVal::Uid(*to_uid)),
                    ("who", HVal::Int(i32::from(*who))),
                    ("fast", HVal::Bool(*fast)),
                    ("fromReaction", HVal::Bool(from_reaction.is_some())),
                ]),
                _ => HVal::Null,
            },
            QueuedEventV2::Reaction {
                target_uid,
                target_area,
                via,
                reaction,
                from_damage,
            } => match prop {
                "target" | "character" => HVal::Uid(*target_uid),
                "caller" => HVal::Uid(via.caller_uid),
                "type" | "reaction" => HVal::Int(*reaction as i32),
                "fromDamage" => HVal::Bool(*from_damage),
                "who" => HVal::Int(i32::from(target_area.who)),
                "viaWho" => HVal::Int(i32::from(via.caller_area.who)),
                "targetWho" => HVal::Int(i32::from(target_area.who)),
                "where" => HVal::Str(if target_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "here" => HVal::Str(if (target_area.who ^ 1) == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "reactionInfo" => HVal::Obj(vec![
                    ("type", HVal::Int(*reaction as i32)),
                    (
                        "fromDamage",
                        if *from_damage {
                            HVal::Obj(vec![
                                ("source", HVal::Uid(via.caller_uid)),
                                ("target", HVal::Uid(*target_uid)),
                            ])
                        } else {
                            HVal::Null
                        },
                    ),
                    ("target", HVal::Uid(*target_uid)),
                ]),
                _ => HVal::Null,
            },
            QueuedEventV2::GenerateDice { who, dice_kind, .. } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "type" | "diceType" => HVal::Int(*dice_kind as i32),
                _ => HVal::Null,
            },
            QueuedEventV2::ChangeVariable {
                entity_uid,
                entity_area,
                old_value,
                new_value,
                diff_value,
                ..
            } => match prop {
                "entity" | "target" => HVal::Uid(*entity_uid),
                "who" => HVal::Int(i32::from(entity_area.who)),
                "oldValue" => HVal::Int(*old_value),
                "newValue" => HVal::Int(*new_value),
                "diffValue" => HVal::Int(*diff_value),
                "info" => HVal::Obj(vec![
                    ("entity", HVal::Uid(*entity_uid)),
                    ("oldValue", HVal::Int(*old_value)),
                    ("newValue", HVal::Int(*new_value)),
                    ("diffValue", HVal::Int(*diff_value)),
                ]),
                _ => HVal::Null,
            },
            QueuedEventV2::DamageOrHeal {
                is_heal,
                target_uid,
                target_area,
                heal_value,
                heal_via,
                damage_set,
                cause_defeated,
                ..
            } => match prop {
                "target" | "character" => HVal::Uid(*target_uid),
                "targetWho" => HVal::Int(i32::from(target_area.who)),
                "who" => {
                    if *is_heal {
                        HVal::Int(i32::from(heal_via.caller_area.who))
                    } else if let Some(src) = damage_set.first_source() {
                        HVal::Int(i32::from(src.caller_area.who))
                    } else {
                        HVal::Int(i32::from(target_area.who ^ 1))
                    }
                }
                "where" => HVal::Str(if target_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "value" | "totalValue" => HVal::Int(if *is_heal {
                    *heal_value
                } else {
                    damage_set.total_value
                }),
                "causeDefeated" => HVal::Bool(!*is_heal && *cause_defeated),
                "reactions" => {
                    if *is_heal {
                        HVal::List(Vec::new())
                    } else {
                        let mut out = Vec::new();
                        for h in &damage_set.hits[..damage_set.count as usize] {
                            if let Some(r) = h.reaction_kind() {
                                let v = HVal::Int(r as i32);
                                if !out.contains(&v) {
                                    out.push(v);
                                }
                            }
                        }
                        HVal::List(out)
                    }
                }
                "damages" => {
                    if *is_heal {
                        HVal::List(Vec::new())
                    } else {
                        let hits = damage_set.hits[..damage_set.count as usize]
                            .iter()
                            .map(|h| {
                                let skill_off_id = if h.via.skill_idx != INVALID_SKILL {
                                    ctx.reg.skills[h.via.skill_idx as usize].official_id
                                } else {
                                    0
                                };
                                HVal::Obj(vec![
                                    ("target", HVal::Uid(damage_set.target_uid)),
                                    ("type", HVal::Int(h.dmg_type as i32)),
                                    ("value", HVal::Int(i32::from(h.value))),
                                    (
                                        "reaction",
                                        h.reaction_kind()
                                            .map_or(HVal::Null, |r| HVal::Int(r as i32)),
                                    ),
                                    (
                                        "via",
                                        HVal::Obj(vec![
                                            ("caller", HVal::Uid(h.via.caller_uid)),
                                            ("definition", HVal::DefObj(skill_off_id, false)),
                                        ]),
                                    ),
                                ])
                            })
                            .collect();
                        HVal::List(hits)
                    }
                }
                "types" => {
                    if *is_heal {
                        HVal::List(vec![HVal::Int(DamageKind::Heal as i32)])
                    } else {
                        let mut out = Vec::new();
                        for b in 0..10u8 {
                            if (damage_set.dmg_types_mask & (1 << b)) != 0 {
                                out.push(HVal::Int(i32::from(b)));
                            }
                        }
                        HVal::List(out)
                    }
                }
                "source" | "firstSource" => {
                    if *is_heal {
                        HVal::Uid(heal_via.caller_uid)
                    } else {
                        damage_set
                            .first_source()
                            .map_or(HVal::Null, |s| HVal::Uid(s.caller_uid))
                    }
                }
                _ => HVal::Null,
            },
            QueuedEventV2::Enter {
                entity_uid,
                entity_area,
                entity_def,
                overridden,
                overridden_vars,
                ..
            } => match prop {
                "entity" | "newState" => HVal::Uid(*entity_uid),
                "overridden" => {
                    if *overridden {
                        let ed = &ctx.reg.entities[*entity_def as usize];
                        let mut var_pairs = Vec::with_capacity(ed.var_configs.len());
                        for (slot, vc) in ed.var_configs.iter().enumerate() {
                            if slot < 6 {
                                var_pairs.push((
                                    ctx.reg.var_names[vc.var_id as usize],
                                    HVal::Int(overridden_vars[slot]),
                                ));
                            }
                        }
                        HVal::Obj(vec![
                            ("id", HVal::Uid(*entity_uid)),
                            ("variables", HVal::Obj(var_pairs)),
                            ("definition", HVal::DefObj(ed.official_id, false)),
                        ])
                    } else {
                        HVal::Null
                    }
                }
                "who" => HVal::Int(i32::from(entity_area.who)),
                "where" => HVal::Str(if entity_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                _ => HVal::Null,
            },
            QueuedEventV2::Dispose {
                entity_uid,
                entity_area,
                reason,
                snapshot_dice_cost,
                via,
                ..
            } => match prop {
                "entity" | "card" => HVal::Uid(*entity_uid),
                "who" => HVal::Int(i32::from(entity_area.who)),
                "where" => HVal::Str(if entity_area.who == ctx.self_who {
                    "my"
                } else {
                    "opp"
                }),
                "via" => {
                    if via.caller_uid.is_some() || via.skill_idx != INVALID_SKILL {
                        HVal::Obj(vec![
                            ("caller", HVal::Uid(via.caller_uid)),
                            (
                                "definition",
                                HVal::DefObj(
                                    if via.skill_idx != INVALID_SKILL {
                                        ctx.reg.skills[via.skill_idx as usize].official_id
                                    } else {
                                        0
                                    },
                                    false,
                                ),
                            ),
                        ])
                    } else {
                        HVal::Null
                    }
                }
                "from" => HVal::Obj(vec![
                    ("who", HVal::Int(i32::from(entity_area.who))),
                    ("type", HVal::Str(area_kind_to_str(entity_area.kind))),
                ]),
                "originalCost" => HVal::Int(i32::from(*snapshot_dice_cost)),
                "reason" => HVal::Str(match reason {
                    DisposeReason::Discard => "discard",
                    DisposeReason::Overflow => "overflow",
                    DisposeReason::ElementalTuning => "elementalTuning",
                    DisposeReason::EventCardPlayed => "eventCardPlayed",
                    DisposeReason::MasterDefeated => "masterDefeated",
                    DisposeReason::UsageZero => "usageZero",
                    DisposeReason::DurationZero => "durationZero",
                    DisposeReason::EquipOverridden => "equipmentReplaced",
                    _ => "unspecified",
                }),
                _ => HVal::Null,
            },
            QueuedEventV2::EntrySettled {
                entity_uid,
                entity_area,
                from_drawn,
                overflowed,
                ..
            } => match prop {
                "entity" | "card" => HVal::Uid(*entity_uid),
                "who" => HVal::Int(i32::from(entity_area.who)),
                "fromDrawn" => HVal::Bool(*from_drawn),
                "overflowed" => HVal::Bool(*overflowed),
                _ => HVal::Null,
            },
            QueuedEventV2::SelectCardDone {
                who, chosen_def, ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "selected" => {
                    if *chosen_def != INVALID_DEF {
                        HVal::Def(ctx.reg.entities[*chosen_def as usize].official_id)
                    } else {
                        HVal::Null
                    }
                }
                _ => HVal::Null,
            },
            QueuedEventV2::SelectOptionDone {
                who, chosen_idx, ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "selectedIndex" => HVal::Int(i32::from(*chosen_idx)),
                _ => HVal::Null,
            },
            QueuedEventV2::Adventure { who, .. } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                _ => HVal::Null,
            },
            QueuedEventV2::Custom {
                who,
                entity_uid,
                arg,
                ..
            } => match prop {
                "who" => HVal::Int(i32::from(*who)),
                "entity" | "caller" => HVal::Uid(*entity_uid),
                "arg" => custom_arg_to_hval(ctx, *arg),
                _ => HVal::Null,
            },
            _ => HVal::Null,
        },
        CurrentEvent::SnippetArg(u) => h_get_prop(ctx, &HVal::Uid(*u), prop),
        CurrentEvent::None => HVal::Null,
    }
}

pub fn hval_to_custom_arg(ctx: &EngineCtx<'_>, val: &HVal) -> CustomArgV2 {
    match val {
        HVal::Event => ctx.current_event_as_custom_arg(),
        HVal::Uid(u) | HVal::UidSnap(u, _) => CustomArgV2::Uid(*u),
        HVal::Int(n) => CustomArgV2::Int(*n),
        HVal::Player(w) => CustomArgV2::Int(i32::from(*w)),
        _ => CustomArgV2::None,
    }
}

fn custom_arg_to_hval(ctx: &EngineCtx<'_>, arg: CustomArgV2) -> HVal {
    match arg {
        CustomArgV2::None => HVal::Null,
        CustomArgV2::Int(n) => HVal::Int(n),
        CustomArgV2::Uid(u) => HVal::Uid(u),
        CustomArgV2::DamageSet(ds, cause_defeated) => {
            let hits = ds.hits[..ds.count as usize]
                .iter()
                .map(|h| {
                    let skill_off_id = if h.via.skill_idx != INVALID_SKILL {
                        ctx.reg.skills[h.via.skill_idx as usize].official_id
                    } else {
                        0
                    };
                    HVal::Obj(vec![
                        ("target", HVal::Uid(ds.target_uid)),
                        ("type", HVal::Int(h.dmg_type as i32)),
                        ("value", HVal::Int(i32::from(h.value))),
                        (
                            "via",
                            HVal::Obj(vec![
                                ("caller", HVal::Uid(h.via.caller_uid)),
                                ("definition", HVal::DefObj(skill_off_id, false)),
                            ]),
                        ),
                    ])
                })
                .collect();
            HVal::Obj(vec![
                ("target", HVal::Uid(ds.target_uid)),
                ("value", HVal::Int(ds.total_value)),
                ("totalValue", HVal::Int(ds.total_value)),
                ("causeDefeated", HVal::Bool(cause_defeated)),
                ("damages", HVal::List(hits)),
            ])
        }
    }
}

/// Read property from any of the 12 global Extensions (`ExtensionsState`).
pub fn h_get_ext_prop(ctx: &EngineCtx<'_>, ext_idx: u8, prop: &str) -> HVal {
    let off = ctx.reg.extensions[ext_idx as usize].official_id;
    let ex = &ctx.state.extensions;
    let defs_to_list = |defs: &[DefIdx]| -> HVal {
        HVal::List(
            defs.iter()
                .map(|&d| HVal::Def(ctx.reg.entities[d as usize].official_id))
                .collect(),
        )
    };
    let u8_to_list =
        |xs: &[u8]| -> HVal { HVal::List(xs.iter().map(|&b| HVal::Int(i32::from(b))).collect()) };
    match (off, prop) {
        (50002602, "absorbed") => HVal::List(vec![
            u8_to_list(ex.absorbed[0].as_slice()),
            u8_to_list(ex.absorbed[1].as_slice()),
        ]),
        (50011013, "used") => HVal::List(vec![
            HVal::Bool(ex.frostflake_used[0]),
            HVal::Bool(ex.frostflake_used[1]),
        ]),
        (50012176, "reactionCount") => HVal::List(vec![
            HVal::Int(i32::from(ex.lunar_reaction_count[0])),
            HVal::Int(i32::from(ex.lunar_reaction_count[1])),
        ]),
        (50021052, "usedCount") => HVal::List(vec![
            HVal::Int(i32::from(ex.radiance_in_flux_count[0])),
            HVal::Int(i32::from(ex.radiance_in_flux_count[1])),
        ]),
        (50211081, "count") => HVal::List(vec![
            HVal::Int(i32::from(ex.rite_of_resurrection_count[0])),
            HVal::Int(i32::from(ex.rite_of_resurrection_count[1])),
        ]),
        (50301306, "techniquesPlayedCount") => HVal::List(vec![
            HVal::Int(i32::from(ex.techniques_played_count[0])),
            HVal::Int(i32::from(ex.techniques_played_count[1])),
        ]),
        (50311308, "defIds") => HVal::List(vec![
            defs_to_list(ex.non_initial_played[0].as_slice()),
            defs_to_list(ex.non_initial_played[1].as_slice()),
        ]),
        (50322022, "disposedSupportCount") => HVal::List(vec![
            HVal::Int(i32::from(ex.disposed_support_count[0])),
            HVal::Int(i32::from(ex.disposed_support_count[1])),
        ]),
        (50322023, "damages") => HVal::List(vec![
            u8_to_list(ex.damage_types[0].as_slice()),
            u8_to_list(ex.damage_types[1].as_slice()),
        ]),
        (50323006, "played") => HVal::List(vec![
            defs_to_list(ex.card_played[0].as_slice()),
            defs_to_list(ex.card_played[1].as_slice()),
        ]),
        (50332024, "first") => HVal::List(vec![
            HVal::Bool(ex.lyresong_is_first[0]),
            HVal::Bool(ex.lyresong_is_first[1]),
        ]),
        (50332051, "disposedSupportCount") => HVal::List(vec![
            HVal::Int(i32::from(ex.disposed_support_and_summons[0].0)),
            HVal::Int(i32::from(ex.disposed_support_and_summons[1].0)),
        ]),
        (50332051, "disposedSummonsCount") => HVal::List(vec![
            HVal::Int(i32::from(ex.disposed_support_and_summons[0].1)),
            HVal::Int(i32::from(ex.disposed_support_and_summons[1].1)),
        ]),
        _ => HVal::Null,
    }
}

/// Write back an updated extension state (`setExtensionState` or extension mutator).
pub fn h_set_ext_field(ctx: &mut EngineCtx<'_>, ext_idx: u8, prop: &str, who: usize, val: HVal) {
    if who > 1 {
        return;
    }
    let off = ctx.reg.extensions[ext_idx as usize].official_id;
    let ex = &mut ctx.state.extensions;
    match (off, prop) {
        (50002602, "absorbed") => {
            ex.absorbed[who].clear();
            if let HVal::List(items) = val {
                for it in items {
                    let e = it.as_i32();
                    if (1..=7).contains(&e) && !ex.absorbed[who].as_slice().contains(&(e as u8)) {
                        ex.absorbed[who].push(e as u8);
                    }
                }
            }
        }
        (50011013, "used") => ex.frostflake_used[who] = val.is_truthy(),
        (50012176, "reactionCount") => ex.lunar_reaction_count[who] = val.as_i32().max(0) as u16,
        (50021052, "usedCount") => ex.radiance_in_flux_count[who] = val.as_i32().max(0) as u16,
        (50211081, "count") => ex.rite_of_resurrection_count[who] = val.as_i32().max(0) as u16,
        (50301306, "techniquesPlayedCount") => {
            ex.techniques_played_count[who] = val.as_i32().max(0) as u16;
        }
        (50311308, "defIds") => {
            ex.non_initial_played[who].clear();
            if let HVal::List(items) = val {
                for it in items {
                    if let Some(didx) = ctx.reg.find_entity(it.as_u32())
                        && !ex.non_initial_played[who].as_slice().contains(&didx)
                        && ex.non_initial_played[who].len() < 32
                    {
                        ex.non_initial_played[who].push(didx);
                    }
                }
            }
        }
        (50322022, "disposedSupportCount") => {
            ex.disposed_support_count[who] = val.as_i32().max(0) as u16;
        }
        (50322023, "damages") => {
            ex.damage_types[who].clear();
            if let HVal::List(items) = val {
                for it in items {
                    let b = it.as_i32();
                    if (0..10).contains(&b) && !ex.damage_types[who].as_slice().contains(&(b as u8))
                    {
                        ex.damage_types[who].push(b as u8);
                    }
                }
            }
        }
        (50323006, "played") => {
            ex.card_played[who].clear();
            if let HVal::List(items) = val {
                for it in items {
                    if let Some(didx) = ctx.reg.find_entity(it.as_u32())
                        && !ex.card_played[who].as_slice().contains(&didx)
                        && ex.card_played[who].len() < 32
                    {
                        ex.card_played[who].push(didx);
                    }
                }
            }
        }
        (50332024, "first") => ex.lyresong_is_first[who] = val.is_truthy(),
        (50332051, "disposedSupportCount") => {
            ex.disposed_support_and_summons[who].0 = val.as_i32().max(0) as u16;
        }
        (50332051, "disposedSummonsCount") => {
            ex.disposed_support_and_summons[who].1 = val.as_i32().max(0) as u16;
        }
        _ => {}
    }
}

/// Build list of phase damage records (`who_mode`: 0, 1, or 2 = both players) as `HVal::Obj` for `:hasPhaseDamage`.
pub fn h_phase_damage_list(ctx: &EngineCtx<'_>, who_mode: u8) -> Vec<HVal> {
    let mut out = Vec::new();
    let players: &[usize] = match who_mode {
        0 => &[0],
        1 => &[1],
        _ => &[0, 1],
    };
    for &w in players {
        for rec in ctx.state.players[w].phase_damage_log.iter() {
            let mut types = Vec::new();
            for b in 0..10u8 {
                if (rec.dmg_types_mask & (1 << b)) != 0 {
                    types.push(HVal::Int(i32::from(b)));
                }
            }
            out.push(HVal::Obj(vec![
                ("target", HVal::Uid(rec.target_uid)),
                ("targetWho", HVal::Int(i32::from(rec.target_who))),
                ("totalValue", HVal::Int(i32::from(rec.total_value))),
                ("causeDefeated", HVal::Bool((rec.flags & 1) != 0)),
                ("types", HVal::List(types)),
                ("__dmg_mask", HVal::Int(i32::from(rec.dmg_types_mask))),
            ]));
        }
    }
    out
}

/// Build list of phase reaction records (`who_mode`: 0, 1, or 2 = both players) as `HVal::Obj` for `:hasPhaseReaction`.
pub fn h_phase_reaction_list(ctx: &EngineCtx<'_>, who_mode: u8) -> Vec<HVal> {
    let mut out = Vec::new();
    let players: &[usize] = match who_mode {
        0 => &[0],
        1 => &[1],
        _ => &[0, 1],
    };
    for &w in players {
        for rec in ctx.state.players[w].phase_reaction_log.iter() {
            out.push(HVal::Obj(vec![
                ("type", HVal::Int(i32::from(rec.reaction))),
                ("who", HVal::Int(i32::from(rec.via_who))),
                ("targetWho", HVal::Int(i32::from(rec.target_who))),
            ]));
        }
    }
    out
}

/// Dynamic index access `obj[key]` (handles arrays, objects, extension arrays, variables).
pub fn h_index(ctx: &EngineCtx<'_>, obj: &HVal, key: &HVal) -> HVal {
    match (obj, key) {
        (HVal::List(items), _) => {
            let idx = key.as_i32();
            if idx >= 0 {
                items.get(idx as usize).cloned().unwrap_or(HVal::Null)
            } else {
                HVal::Null
            }
        }
        (HVal::Obj(pairs), HVal::Str(s)) => pairs
            .iter()
            .find(|(k, _)| *k == *s)
            .map_or(HVal::Null, |(_, v)| v.clone()),
        (HVal::Obj(pairs), _) => {
            let ks = key.as_i32().to_string();
            pairs
                .iter()
                .find(|(k, _)| *k == ks)
                .map_or(HVal::Null, |(_, v)| v.clone())
        }
        (HVal::Vars(uid), HVal::Str(s)) => {
            if let Some(vid) = ctx.reg.find_var_id(s) {
                get_var_raw(ctx.reg, ctx.state, *uid, vid).map_or(HVal::Null, HVal::Int)
            } else {
                HVal::Null
            }
        }
        _ => HVal::Null,
    }
}

/// Read-only method bridge for compiled filters (`&EngineCtx<'_>`).
pub fn h_call_method_ro(ctx: &EngineCtx<'_>, recv: &HVal, method: &str, args: &[HVal]) -> HVal {
    match recv {
        HVal::Null => HVal::Null,
        HVal::List(items) => match method {
            "includes" | "has" => {
                let needle = args.first().unwrap_or(&HVal::Null);
                HVal::Bool(items.iter().any(|x| x.js_eq(needle)))
            }
            "indexOf" => {
                let needle = args.first().unwrap_or(&HVal::Null);
                match items.iter().position(|x| x.js_eq(needle)) {
                    Some(i) => HVal::Int(i as i32),
                    None => HVal::Int(-1),
                }
            }
            "slice" => {
                let len = items.len() as i32;
                let s = args.first().map_or(0, HVal::as_i32);
                let e = args.get(1).map_or(len, HVal::as_i32);
                let start = if s < 0 { (len + s).max(0) } else { s.min(len) } as usize;
                let end = if e < 0 { (len + e).max(0) } else { e.min(len) } as usize;
                if start >= end {
                    HVal::List(Vec::new())
                } else {
                    HVal::List(items[start..end].to_vec())
                }
            }
            "at" => {
                let len = items.len() as i32;
                let idx = args.first().map_or(0, HVal::as_i32);
                let real = if idx < 0 { len + idx } else { idx };
                if real >= 0 && real < len {
                    items[real as usize].clone()
                } else {
                    HVal::Null
                }
            }
            "exclude" => {
                let needle = args.first().unwrap_or(&HVal::Null);
                HVal::List(items.iter().filter(|x| !x.js_eq(needle)).cloned().collect())
            }
            _ => HVal::Null,
        },
        HVal::Uid(uid) | HVal::UidSnap(uid, _) => h_call_entity_method_ro(ctx, *uid, method, args),
        HVal::Event => h_call_event_method_ro(ctx, method, args),
        HVal::Obj(_) => match method {
            "hasElementalType" => {
                let mask = recv.get_obj_field("__dmg_mask").map_or(0, HVal::as_i32) as u16;
                HVal::Bool((mask & 0b1111_1110) != 0)
            }
            "relatedTo" => {
                let dt = DamageKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
                let rx_v = recv.get_obj_field("type").map_or(0, HVal::as_i32);
                HVal::Bool(ReactionKind::from_u16(rx_v as u16).is_some_and(|r| r.related_to(dt)))
            }
            _ => HVal::Null,
        },
        HVal::Def(def_id) | HVal::DefObj(def_id, _) => match method {
            "diceCost" | "originalPlayCost" => {
                if let Some(didx) = ctx.reg.find_entity(*def_id) {
                    let ps = ctx.reg.entities[didx as usize].play_skill;
                    if ps != INVALID_SKILL
                        && let Some(ic) = ctx.reg.skills[ps as usize].init_cfg
                    {
                        return HVal::Int(i32::from(ic.required_cost.dice_total()));
                    }
                }
                HVal::Int(0)
            }
            _ => HVal::Null,
        },
        _ => HVal::Null,
    }
}

fn h_call_entity_method_ro(ctx: &EngineCtx<'_>, uid: Uid, method: &str, args: &[HVal]) -> HVal {
    match method {
        "latest" | "cast" => HVal::Uid(uid),
        "isMine" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                HVal::Bool(info.area.who == ctx.self_who)
            } else {
                HVal::Bool(false)
            }
        }
        "isActive" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                HVal::Bool(ctx.state.players[info.area.who as usize].active_char_uid == uid)
            } else {
                HVal::Bool(false)
            }
        }
        "element" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                HVal::Int(tag_bit::element_from_tags(info.tags) as i32)
            } else {
                HVal::Int(0)
            }
        }
        "weaponTag" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                for &(bit, name) in &[
                    (tag_bit::SWORD, "sword"),
                    (tag_bit::CLAYMORE, "claymore"),
                    (tag_bit::POLE, "pole"),
                    (tag_bit::CATALYST, "catalyst"),
                    (tag_bit::BOW, "bow"),
                ] {
                    if (info.tags & bit) != 0 {
                        return HVal::Str(name);
                    }
                }
                return HVal::Str("otherWeapon");
            }
            HVal::Str("otherWeapon")
        }
        "nationTags" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                let mut out = Vec::new();
                for &(bit, name) in &[
                    (tag_bit::MONDSTADT, "mondstadt"),
                    (tag_bit::LIYUE, "liyue"),
                    (tag_bit::INAZUMA, "inazuma"),
                    (tag_bit::SUMERU, "sumeru"),
                    (tag_bit::FONTAINE, "fontaine"),
                    (tag_bit::NATLAN, "natlan"),
                    (tag_bit::NODKRAI, "nodkrai"),
                    (tag_bit::FATUI, "fatui"),
                    (tag_bit::EREMITE, "eremite"),
                    (tag_bit::MONSTER, "monster"),
                    (tag_bit::HILICHURL, "hilichurl"),
                    (tag_bit::SACREAD, "sacread"),
                    (tag_bit::CALAMITY, "calamity"),
                ] {
                    if (info.tags & bit) != 0 {
                        out.push(HVal::Str(name));
                    }
                }
                return HVal::List(out);
            }
            HVal::List(Vec::new())
        }
        "hasEquipment" | "hasStatus" => {
            let want_def = args.first().map_or(0, HVal::as_u32);
            let want_kind = if method == "hasEquipment" {
                EntityKind::Equipment
            } else {
                EntityKind::Status
            };
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && info.kind == EntityKind::Character
                && let Some(ch) = ctx.state.players[info.area.who as usize]
                    .characters
                    .iter()
                    .find(|c| c.uid == uid)
            {
                for e in ch.entities.iter() {
                    let ed = &ctx.reg.entities[e.def_idx as usize];
                    if ed.kind == want_kind && (want_def == 0 || ed.official_id == want_def) {
                        return HVal::Uid(e.uid);
                    }
                }
            }
            HVal::Null
        }
        "hasWeapon" | "hasArtifact" | "hasTechnique" | "hasNightsoulsBlessing" => {
            let want_bit = match method {
                "hasWeapon" => tag_bit::WEAPON,
                "hasArtifact" => tag_bit::ARTIFACT,
                "hasTechnique" => tag_bit::TECHNIQUE,
                _ => tag_bit::NIGHTSOULS_BLESSING,
            };
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && info.kind == EntityKind::Character
                && let Some(ch) = ctx.state.players[info.area.who as usize]
                    .characters
                    .iter()
                    .find(|c| c.uid == uid)
            {
                for e in ch.entities.iter() {
                    if (ctx.reg.entities[e.def_idx as usize].tags & want_bit) != 0 {
                        return HVal::Uid(e.uid);
                    }
                }
            }
            HVal::Null
        }
        "diceCost" | "diceCostSize" | "currentDiceCostSize" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && info.kind != EntityKind::Character
            {
                let (cost, _, _, _) =
                    effective_card_cost(ctx.reg, ctx.state, info.area.who, uid, info.def_idx);
                return HVal::Int(i32::from(cost.dice_total()));
            }
            for p in &ctx.state.players {
                if let Some(rm) = p.removed_entities.iter().find(|r| r.uid == uid) {
                    return HVal::Int(i32::from(rm.snapshot_dice_cost));
                }
            }
            HVal::Int(0)
        }
        "empowered" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                let emp = ctx.reg.common_defs.empowerment;
                let has = ctx.state.players[info.area.who as usize]
                    .attachments
                    .iter()
                    .any(|a| a.host_uid == uid && a.def_idx == emp);
                return HVal::Bool(has);
            }
            HVal::Bool(false)
        }
        "withAttachment" => {
            let want = args.first().map_or(0, HVal::as_u32);
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                for a in ctx.state.players[info.area.who as usize].attachments.iter() {
                    if a.host_uid == uid
                        && (want == 0 || ctx.reg.entities[a.def_idx as usize].official_id == want)
                    {
                        return HVal::Uid(a.uid);
                    }
                }
            }
            HVal::Null
        }
        "getVariable" => {
            let name = args.first().map_or("", HVal::as_str);
            if let Some(vid) = ctx.reg.find_var_id(name) {
                get_var_raw(ctx.reg, ctx.state, uid, vid).map_or(HVal::Null, HVal::Int)
            } else {
                HVal::Null
            }
        }
        _ => HVal::Null,
    }
}

fn h_call_event_method_ro(ctx: &EngineCtx<'_>, method: &str, args: &[HVal]) -> HVal {
    match method {
        "isSkillType" | "viaSkillType" => {
            let want_kind = match args.first().map_or("", HVal::as_str) {
                "normal" => SkillKind::Normal,
                "elemental" => SkillKind::Elemental,
                "burst" => SkillKind::Burst,
                "technique" => SkillKind::Technique,
                "playCard" => SkillKind::PlayCard,
                _ => return HVal::Bool(false),
            };
            let actual = match &ctx.event {
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { via, .. }) => {
                    Some(via.skill_kind)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyHeal { via, .. }) => {
                    Some(via.skill_kind)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { via, .. }) => {
                    Some(via.skill_kind)
                }
                CurrentEvent::Queued(QueuedEventV2::UseSkill { via, .. }) => Some(via.skill_kind),
                CurrentEvent::Queued(QueuedEventV2::Reaction { via, .. }) => Some(via.skill_kind),
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal,
                    heal_via,
                    damage_set,
                    ..
                }) => {
                    if *is_heal {
                        Some(heal_via.skill_kind)
                    } else {
                        damage_set.first_source().map(|s| s.skill_kind)
                    }
                }
                CurrentEvent::ModifyAction(a) => {
                    if a.skill_idx != INVALID_SKILL {
                        Some(ctx.reg.skills[a.skill_idx as usize].skill_kind)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            HVal::Bool(actual == Some(want_kind))
        }
        "isSkillOrTalentOf" => HVal::Bool(eval_is_skill_or_talent_of(ctx, args)),
        "hasCardTag" | "hasOneOfCardTag" => {
            let def_idx = match &ctx.event {
                CurrentEvent::ModifyAction(a) if a.action_kind == 1 => Some(a.card_or_skill_def),
                CurrentEvent::Queued(QueuedEventV2::PlayCard { card_def, .. }) => Some(*card_def),
                CurrentEvent::Queued(QueuedEventV2::Dispose { entity_def, .. }) => {
                    Some(*entity_def)
                }
                CurrentEvent::Queued(QueuedEventV2::EntrySettled { entity_def, .. }) => {
                    Some(*entity_def)
                }
                _ => None,
            };
            let Some(didx) = def_idx.filter(|&d| d != INVALID_DEF) else {
                return HVal::Bool(false);
            };
            let tags = ctx.reg.entities[didx as usize].tags;
            if method == "hasCardTag" {
                let bit = tag_str_to_bit(args.first().map_or("", HVal::as_str));
                HVal::Bool((tags & bit) != 0)
            } else {
                let mut any = false;
                for a in args {
                    if let HVal::List(xs) = a {
                        for x in xs {
                            if (tags & tag_str_to_bit(x.as_str())) != 0 {
                                any = true;
                            }
                        }
                    } else if (tags & tag_str_to_bit(a.as_str())) != 0 {
                        any = true;
                    }
                }
                HVal::Bool(any)
            }
        }
        "canDeductCostOfType" => {
            let dk = DiceKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let ok = match &ctx.event {
                CurrentEvent::ModifyAction(a) => match dk {
                    DiceKind::OmniOrAligned => a.cost.dice_total() > 0,
                    DiceKind::Void => a.cost.counts[DiceKind::Void as usize] > 0,
                    _ => {
                        a.cost.counts[dk as usize] > 0 || a.cost.counts[DiceKind::Void as usize] > 0
                    }
                },
                _ => false,
            };
            HVal::Bool(ok)
        }
        "originalPlayCost" => match &ctx.event {
            CurrentEvent::Queued(QueuedEventV2::PlayCard {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.snapshot_dice_cost)),
            _ => HVal::Int(0),
        },
        "playCost" | "diceCost" | "diceCostSize" => match &ctx.event {
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.cost.dice_total())),
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            CurrentEvent::Queued(QueuedEventV2::PlayCard {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            _ => HVal::Int(0),
        },
        "currentDiceCostSize" => match &ctx.event {
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.snapshot_dice_cost)),
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            CurrentEvent::Queued(QueuedEventV2::PlayCard {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            _ => HVal::Int(0),
        },
        "costSize" => match &ctx.event {
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.cost.total_all())),
            _ => HVal::Int(0),
        },
        "canDeductCost" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::ModifyAction(a) if a.cost.dice_total() > 0
        )),
        "canDeductVoidCost" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::ModifyAction(a) if a.cost.counts[DiceKind::Void as usize] > 0
        )),
        "isFast" => HVal::Bool(match &ctx.event {
            CurrentEvent::ModifyAction(a) => a.is_fast,
            CurrentEvent::Queued(QueuedEventV2::Action { is_fast, .. }) => *is_fast,
            CurrentEvent::Queued(QueuedEventV2::SwitchActive { fast, .. }) => *fast,
            _ => false,
        }),
        "isDiscard" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                reason: DisposeReason::Discard | DisposeReason::Overflow,
                ..
            })
        )),
        "isTuning" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                reason: DisposeReason::ElementalTuning,
                ..
            })
        )),
        "isDamage" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::DamageOrHeal { is_heal: false, .. })
        )),
        "isDiscardOrTuning" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                reason: DisposeReason::Discard
                    | DisposeReason::Overflow
                    | DisposeReason::ElementalTuning,
                ..
            })
        )),
        "isSwitchActive" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Action { action_kind: 0, .. })
                | CurrentEvent::ModifyAction(ModifyActionArg { action_kind: 0, .. })
        )),
        "isPlayCard" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Action { action_kind: 1, .. })
                | CurrentEvent::ModifyAction(ModifyActionArg { action_kind: 1, .. })
        )),
        "isUseSkill" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Action {
                action_kind: 2 | 3,
                ..
            }) | CurrentEvent::ModifyAction(ModifyActionArg {
                action_kind: 2 | 3,
                ..
            })
        )),
        "hasElementalType" => {
            let mask = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.dmg_types_mask,
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { dmg_type, .. }) => {
                    1u16 << (*dmg_type as u8)
                }
                _ => 0,
            };
            HVal::Bool((mask & 0b1111_1110) != 0)
        }
        "firstSwirlableType" => match &ctx.event {
            CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                damage_set,
                ..
            }) => {
                for h in &damage_set.hits[..damage_set.count as usize] {
                    if matches!(
                        h.dmg_type,
                        DamageKind::Cryo
                            | DamageKind::Hydro
                            | DamageKind::Pyro
                            | DamageKind::Electro
                    ) {
                        return HVal::Int(h.dmg_type as i32);
                    }
                }
                HVal::Null
            }
            CurrentEvent::Inline(InlineEventArg::ModifyDamage { dmg_type, .. })
                if matches!(
                    dmg_type,
                    DamageKind::Cryo | DamageKind::Hydro | DamageKind::Pyro | DamageKind::Electro
                ) =>
            {
                HVal::Int(*dmg_type as i32)
            }
            _ => HVal::Null,
        },
        "isSwirl" => {
            let r = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. }) => Some(*reaction),
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    Some(*reaction)
                }
                _ => None,
            };
            HVal::Bool(r.is_some_and(|rx| rx.swirled_element().is_some()))
        }
        "relatedTo" => {
            let dt = DamageKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let r = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. }) => Some(*reaction),
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    Some(*reaction)
                }
                _ => None,
            };
            HVal::Bool(r.is_some_and(|rx| rx.related_to(dt)))
        }
        "getReaction" => {
            let r = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. }) => Some(*reaction),
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    Some(*reaction)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { reaction, .. }) => *reaction,
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.hits[..damage_set.count as usize]
                    .iter()
                    .find_map(|h| h.reaction_kind()),
                _ => None,
            };
            match r {
                Some(rx) => HVal::Int(rx as i32),
                None => HVal::Null,
            }
        }
        "hasReaction" => {
            let want = args.first().map(HVal::as_i32);
            let mask = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.reactions_mask,
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. })
                | CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    reaction_to_bit(*reaction)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { reaction, .. }) => {
                    reaction.map_or(0, reaction_to_bit)
                }
                _ => 0,
            };
            match want {
                None => HVal::Bool(mask != 0),
                Some(rv) => {
                    let hit =
                        reaction_from_i32(rv).is_some_and(|rx| (mask & reaction_to_bit(rx)) != 0);
                    HVal::Bool(hit)
                }
            }
        }
        "isReactionRelatedTo" | "hasReactionRelatedTo" => {
            let elem = DamageKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let mask = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.reactions_mask,
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. })
                | CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    reaction_to_bit(*reaction)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { reaction, .. }) => {
                    reaction.map_or(0, reaction_to_bit)
                }
                _ => 0,
            };
            HVal::Bool((mask & reactions_related_to_elem(elem)) != 0)
        }
        _ => HVal::Null,
    }
}

/// Evaluate common read-only / mutating methods on `HVal` (entity methods, event methods, array/set methods).
pub fn h_call_method(ctx: &mut EngineCtx<'_>, recv: &HVal, method: &str, args: &[HVal]) -> HVal {
    match recv {
        HVal::Null => HVal::Null,
        HVal::List(items) => match method {
            "includes" | "has" => {
                let needle = args.first().unwrap_or(&HVal::Null);
                HVal::Bool(items.iter().any(|x| x.js_eq(needle)))
            }
            "indexOf" => {
                let needle = args.first().unwrap_or(&HVal::Null);
                match items.iter().position(|x| x.js_eq(needle)) {
                    Some(i) => HVal::Int(i as i32),
                    None => HVal::Int(-1),
                }
            }
            "slice" => {
                let len = items.len() as i32;
                let s = args.first().map_or(0, HVal::as_i32);
                let e = args.get(1).map_or(len, HVal::as_i32);
                let start = if s < 0 { (len + s).max(0) } else { s.min(len) } as usize;
                let end = if e < 0 { (len + e).max(0) } else { e.min(len) } as usize;
                if start >= end {
                    HVal::List(Vec::new())
                } else {
                    HVal::List(items[start..end].to_vec())
                }
            }
            "at" => {
                let len = items.len() as i32;
                let idx = args.first().map_or(0, HVal::as_i32);
                let real = if idx < 0 { len + idx } else { idx };
                if real >= 0 && real < len {
                    items[real as usize].clone()
                } else {
                    HVal::Null
                }
            }
            "toReversed" => {
                let mut v = items.clone();
                v.reverse();
                HVal::List(v)
            }
            "concat" => {
                let mut v = items.clone();
                for a in args {
                    if let HVal::List(xs) = a {
                        v.extend(xs.iter().cloned());
                    } else {
                        v.push(a.clone());
                    }
                }
                HVal::List(v)
            }
            "exclude" => {
                let needle = args.first().unwrap_or(&HVal::Null);
                HVal::List(items.iter().filter(|x| !x.js_eq(needle)).cloned().collect())
            }
            _ => HVal::Null,
        },
        HVal::Uid(uid) | HVal::UidSnap(uid, _) => h_call_entity_method(ctx, *uid, method, args),
        HVal::Event => h_call_event_method(ctx, method, args),
        HVal::Obj(_) => match method {
            "hasElementalType" => {
                let mask = recv.get_obj_field("__dmg_mask").map_or(0, HVal::as_i32) as u16;
                HVal::Bool((mask & 0b1111_1110) != 0)
            }
            "relatedTo" => {
                let dt = DamageKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
                let rx_v = recv.get_obj_field("type").map_or(0, HVal::as_i32);
                HVal::Bool(ReactionKind::from_u16(rx_v as u16).is_some_and(|r| r.related_to(dt)))
            }
            _ => HVal::Null,
        },
        HVal::Def(def_id) | HVal::DefObj(def_id, _) => match method {
            "diceCost" | "originalPlayCost" => {
                if let Some(didx) = ctx.reg.find_entity(*def_id) {
                    let ps = ctx.reg.entities[didx as usize].play_skill;
                    if ps != INVALID_SKILL
                        && let Some(ic) = ctx.reg.skills[ps as usize].init_cfg
                    {
                        return HVal::Int(i32::from(ic.required_cost.dice_total()));
                    }
                }
                HVal::Int(0)
            }
            _ => HVal::Null,
        },
        _ => HVal::Null,
    }
}

fn h_call_entity_method(ctx: &mut EngineCtx<'_>, uid: Uid, method: &str, args: &[HVal]) -> HVal {
    match method {
        "latest" | "cast" => HVal::Uid(uid),
        "isMine" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                HVal::Bool(info.area.who == ctx.self_who)
            } else {
                HVal::Bool(false)
            }
        }
        "isActive" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                HVal::Bool(ctx.state.players[info.area.who as usize].active_char_uid == uid)
            } else {
                HVal::Bool(false)
            }
        }
        "element" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                let elem = tag_bit::element_from_tags(info.tags);
                HVal::Int(elem as i32)
            } else {
                HVal::Int(0)
            }
        }
        "weaponTag" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                for &(bit, name) in &[
                    (tag_bit::SWORD, "sword"),
                    (tag_bit::CLAYMORE, "claymore"),
                    (tag_bit::POLE, "pole"),
                    (tag_bit::CATALYST, "catalyst"),
                    (tag_bit::BOW, "bow"),
                ] {
                    if (info.tags & bit) != 0 {
                        return HVal::Str(name);
                    }
                }
                return HVal::Str("otherWeapon");
            }
            HVal::Str("otherWeapon")
        }
        "nationTags" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                let mut out = Vec::new();
                for &(bit, name) in &[
                    (tag_bit::MONDSTADT, "mondstadt"),
                    (tag_bit::LIYUE, "liyue"),
                    (tag_bit::INAZUMA, "inazuma"),
                    (tag_bit::SUMERU, "sumeru"),
                    (tag_bit::FONTAINE, "fontaine"),
                    (tag_bit::NATLAN, "natlan"),
                    (tag_bit::NODKRAI, "nodkrai"),
                    (tag_bit::FATUI, "fatui"),
                    (tag_bit::EREMITE, "eremite"),
                    (tag_bit::MONSTER, "monster"),
                    (tag_bit::HILICHURL, "hilichurl"),
                    (tag_bit::SACREAD, "sacread"),
                    (tag_bit::CALAMITY, "calamity"),
                ] {
                    if (info.tags & bit) != 0 {
                        out.push(HVal::Str(name));
                    }
                }
                return HVal::List(out);
            }
            HVal::List(Vec::new())
        }
        "hasEquipment" | "hasStatus" => {
            let want_def = args.first().map_or(0, HVal::as_u32);
            let want_kind = if method == "hasEquipment" {
                EntityKind::Equipment
            } else {
                EntityKind::Status
            };
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && info.kind == EntityKind::Character
                && let Some(ch) = ctx.state.players[info.area.who as usize]
                    .characters
                    .iter()
                    .find(|c| c.uid == uid)
            {
                for e in ch.entities.iter() {
                    let ed = &ctx.reg.entities[e.def_idx as usize];
                    if ed.kind == want_kind && (want_def == 0 || ed.official_id == want_def) {
                        return HVal::Uid(e.uid);
                    }
                }
            }
            HVal::Null
        }
        "hasWeapon" | "hasArtifact" | "hasTechnique" | "hasNightsoulsBlessing" => {
            let want_bit = match method {
                "hasWeapon" => tag_bit::WEAPON,
                "hasArtifact" => tag_bit::ARTIFACT,
                "hasTechnique" => tag_bit::TECHNIQUE,
                _ => tag_bit::NIGHTSOULS_BLESSING,
            };
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && info.kind == EntityKind::Character
                && let Some(ch) = ctx.state.players[info.area.who as usize]
                    .characters
                    .iter()
                    .find(|c| c.uid == uid)
            {
                for e in ch.entities.iter() {
                    if (ctx.reg.entities[e.def_idx as usize].tags & want_bit) != 0 {
                        return HVal::Uid(e.uid);
                    }
                }
            }
            HVal::Null
        }
        "diceCost" | "diceCostSize" | "currentDiceCostSize" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && info.kind != EntityKind::Character
            {
                let (cost, _, _, _) =
                    effective_card_cost(ctx.reg, ctx.state, info.area.who, uid, info.def_idx);
                return HVal::Int(i32::from(cost.dice_total()));
            }
            // Check removed entities snapshot_dice_cost
            for p in &ctx.state.players {
                if let Some(rm) = p.removed_entities.iter().find(|r| r.uid == uid) {
                    return HVal::Int(i32::from(rm.snapshot_dice_cost));
                }
            }
            HVal::Int(0)
        }
        "empowered" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                let emp = ctx.reg.common_defs.empowerment;
                let has = ctx.state.players[info.area.who as usize]
                    .attachments
                    .iter()
                    .any(|a| a.host_uid == uid && a.def_idx == emp);
                return HVal::Bool(has);
            }
            HVal::Bool(false)
        }
        "withAttachment" => {
            let want = args.first().map_or(0, HVal::as_u32);
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                for a in ctx.state.players[info.area.who as usize].attachments.iter() {
                    if a.host_uid == uid
                        && (want == 0 || ctx.reg.entities[a.def_idx as usize].official_id == want)
                    {
                        return HVal::Uid(a.uid);
                    }
                }
            }
            HVal::Null
        }
        "getVariable" => {
            let name = args.first().map_or("", HVal::as_str);
            if let Some(vid) = ctx.reg.find_var_id(name) {
                match get_var_raw(ctx.reg, ctx.state, uid, vid) {
                    Some(v) => HVal::Int(v),
                    None => HVal::Null,
                }
            } else {
                HVal::Null
            }
        }
        "setVariable" => {
            let name = args.first().map_or("", HVal::as_str);
            let val = args.get(1).map_or(0, HVal::as_i32);
            if let Some(vid) = ctx.reg.find_var_id(name) {
                ctx.var_set(uid, vid, val);
            }
            HVal::Null
        }
        "addVariable" => {
            let name = args.first().map_or("", HVal::as_str);
            let delta = args.get(1).map_or(0, HVal::as_i32);
            if let Some(vid) = ctx.reg.find_var_id(name) {
                ctx.var_add(uid, vid, delta);
            }
            HVal::Null
        }
        "consumeUsage" => {
            let amt = args.first().map_or(1, HVal::as_i32);
            ctx.consume_usage(uid, amt);
            HVal::Null
        }
        "dispose" => {
            ctx.dispose(uid, DisposeReason::Generic, false);
            HVal::Null
        }
        "gainEnergy" => {
            let amt = args.first().map_or(1, HVal::as_i32);
            let before = ctx.var_get(uid, VAR_ENERGY);
            ctx.gain_energy(uid, amt);
            let after = ctx.var_get(uid, VAR_ENERGY);
            HVal::Int((after - before).max(0))
        }
        "loseEnergy" => {
            let amt = args.first().map_or(1, HVal::as_i32);
            let before = ctx.var_get(uid, VAR_ENERGY);
            ctx.gain_energy(uid, -amt);
            let after = ctx.var_get(uid, VAR_ENERGY);
            HVal::Int((before - after).max(0))
        }
        "heal" => {
            let val = args.first().map_or(1, HVal::as_i32);
            ctx.heal_single(val, uid, HealKind::Normal);
            HVal::Null
        }
        "addStatus" => {
            let def_id = args.first().map_or(0, HVal::as_u32);
            let overrides = parse_var_overrides(ctx.reg, args.get(1));
            if let Some(didx) = ctx.reg.find_entity(def_id)
                && let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && let Some(new_u) =
                    ctx.insert_entity_on_stage(didx, info.area.who, uid, &overrides, false)
            {
                return HVal::Uid(new_u);
            }
            HVal::Null
        }
        "unequipWeapon" | "unequipArtifact" => {
            let bit = if method == "unequipWeapon" {
                tag_bit::WEAPON
            } else {
                tag_bit::ARTIFACT
            };
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid)
                && let Some(ch) = ctx.state.players[info.area.who as usize]
                    .characters
                    .iter()
                    .find(|c| c.uid == uid)
                && let Some(eq) = ch
                    .entities
                    .iter()
                    .find(|e| (ctx.reg.entities[e.def_idx as usize].tags & bit) != 0)
            {
                let eq_uid = eq.uid;
                ctx.unequip(eq_uid);
            }
            HVal::Null
        }
        "resetUsagePerRound" => {
            if let Some(info) = find_entity_info(ctx.reg, ctx.state, uid) {
                let configs = if info.kind == EntityKind::Character {
                    ctx.reg.characters[info.def_idx as usize].var_configs
                } else {
                    ctx.reg.entities[info.def_idx as usize].var_configs
                };
                for vc in configs {
                    if ctx.reg.var_names[vc.var_id as usize].starts_with("usagePerRound") {
                        let _ = write_var_raw(ctx.reg, ctx.state, uid, vc.var_id, vc.initial);
                    }
                }
            }
            HVal::Null
        }
        _ => HVal::Null,
    }
}

fn h_call_event_method(ctx: &mut EngineCtx<'_>, method: &str, args: &[HVal]) -> HVal {
    match method {
        // Damage / Heal / Cost / Roll / Reaction mutators
        "increaseDamage" => {
            ctx.e_increase_damage(args.first().map_or(0, HVal::as_i32));
            HVal::Null
        }
        "decreaseDamage" => {
            ctx.e_decrease_damage(args.first().map_or(0, HVal::as_i32));
            HVal::Null
        }
        "multiplyDamage" => {
            ctx.e_multiply_damage(args.first().map_or(2, HVal::as_i32));
            HVal::Null
        }
        "divideDamage" => {
            ctx.e_divide_damage(args.first().map_or(2, HVal::as_i32));
            HVal::Null
        }
        "changeDamageType" => {
            ctx.e_change_damage_type(DamageKind::from_u8(
                args.first().map_or(0, HVal::as_i32) as u8
            ));
            HVal::Null
        }
        "decreaseHeal" => {
            ctx.e_decrease_heal(args.first().map_or(0, HVal::as_i32));
            HVal::Null
        }
        "cancel" => {
            ctx.e_cancel();
            HVal::Null
        }
        "cancelApplyAura" => {
            ctx.e_cancel_apply_aura();
            HVal::Null
        }
        "cancelCoreEffects" => {
            ctx.e_cancel_core_effects();
            HVal::Null
        }
        "setFastAction" => {
            ctx.e_set_fast_action();
            HVal::Null
        }
        "deductOmniCost" => {
            ctx.e_deduct_omni_cost(args.first().map_or(1, HVal::as_i32) as u8);
            HVal::Null
        }
        "deductVoidCost" => {
            ctx.e_deduct_void_cost(args.first().map_or(1, HVal::as_i32) as u8);
            HVal::Null
        }
        "deductCost" => {
            let kind = DiceKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let cnt = args.get(1).map_or(1, HVal::as_i32) as u8;
            ctx.e_deduct_cost(kind, cnt);
            HVal::Null
        }
        "deductAllCost" => {
            ctx.e_deduct_all_cost();
            HVal::Null
        }
        "addCost" => {
            let kind = DiceKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let cnt = args.get(1).map_or(1, HVal::as_i32) as u8;
            ctx.e_add_cost(kind, cnt);
            HVal::Null
        }
        "fixDice" => {
            let kind = DiceKind::from_u8(args.first().map_or(8, HVal::as_i32) as u8);
            let cnt = args.get(1).map_or(1, HVal::as_i32) as u8;
            ctx.e_fix_dice(kind, cnt);
            HVal::Null
        }
        "addRerollCount" => {
            ctx.e_add_reroll_count(args.first().map_or(1, HVal::as_i32) as u8);
            HVal::Null
        }
        // Read-only event predicates (used heavily in filters!)
        "isSkillType" | "viaSkillType" => {
            let want_kind = match args.first().map_or("", HVal::as_str) {
                "normal" => SkillKind::Normal,
                "elemental" => SkillKind::Elemental,
                "burst" => SkillKind::Burst,
                "technique" => SkillKind::Technique,
                "playCard" => SkillKind::PlayCard,
                _ => return HVal::Bool(false),
            };
            let actual = match &ctx.event {
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { via, .. }) => {
                    Some(via.skill_kind)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyHeal { via, .. }) => {
                    Some(via.skill_kind)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { via, .. }) => {
                    Some(via.skill_kind)
                }
                CurrentEvent::Queued(QueuedEventV2::UseSkill { via, .. }) => Some(via.skill_kind),
                CurrentEvent::Queued(QueuedEventV2::Reaction { via, .. }) => Some(via.skill_kind),
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal,
                    heal_via,
                    damage_set,
                    ..
                }) => {
                    if *is_heal {
                        Some(heal_via.skill_kind)
                    } else {
                        damage_set.first_source().map(|s| s.skill_kind)
                    }
                }
                CurrentEvent::ModifyAction(a) => {
                    if a.skill_idx != INVALID_SKILL {
                        Some(ctx.reg.skills[a.skill_idx as usize].skill_kind)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            HVal::Bool(actual == Some(want_kind))
        }
        "isSkillOrTalentOf" => HVal::Bool(eval_is_skill_or_talent_of(ctx, args)),
        "hasCardTag" | "hasOneOfCardTag" => {
            let def_idx = match &ctx.event {
                CurrentEvent::ModifyAction(a) if a.action_kind == 1 => Some(a.card_or_skill_def),
                CurrentEvent::Queued(QueuedEventV2::PlayCard { card_def, .. }) => Some(*card_def),
                CurrentEvent::Queued(QueuedEventV2::Dispose { entity_def, .. }) => {
                    Some(*entity_def)
                }
                CurrentEvent::Queued(QueuedEventV2::EntrySettled { entity_def, .. }) => {
                    Some(*entity_def)
                }
                _ => None,
            };
            let Some(didx) = def_idx.filter(|&d| d != INVALID_DEF) else {
                return HVal::Bool(false);
            };
            let tags = ctx.reg.entities[didx as usize].tags;
            if method == "hasCardTag" {
                let bit = tag_str_to_bit(args.first().map_or("", HVal::as_str));
                HVal::Bool((tags & bit) != 0)
            } else {
                let mut any = false;
                for a in args {
                    if let HVal::List(xs) = a {
                        for x in xs {
                            if (tags & tag_str_to_bit(x.as_str())) != 0 {
                                any = true;
                            }
                        }
                    } else if (tags & tag_str_to_bit(a.as_str())) != 0 {
                        any = true;
                    }
                }
                HVal::Bool(any)
            }
        }
        "canDeductCostOfType" => {
            let dk = DiceKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let ok = match &ctx.event {
                CurrentEvent::ModifyAction(a) => match dk {
                    DiceKind::OmniOrAligned => a.cost.dice_total() > 0,
                    DiceKind::Void => a.cost.counts[DiceKind::Void as usize] > 0,
                    _ => {
                        a.cost.counts[dk as usize] > 0 || a.cost.counts[DiceKind::Void as usize] > 0
                    }
                },
                _ => false,
            };
            HVal::Bool(ok)
        }
        "originalPlayCost" => match &ctx.event {
            CurrentEvent::Queued(QueuedEventV2::PlayCard {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.snapshot_dice_cost)),
            _ => HVal::Int(0),
        },
        "playCost" | "diceCost" | "diceCostSize" => match &ctx.event {
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.cost.dice_total())),
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            CurrentEvent::Queued(QueuedEventV2::PlayCard {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            _ => HVal::Int(0),
        },
        "currentDiceCostSize" => match &ctx.event {
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.snapshot_dice_cost)),
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            CurrentEvent::Queued(QueuedEventV2::PlayCard {
                snapshot_dice_cost, ..
            }) => HVal::Int(i32::from(*snapshot_dice_cost)),
            _ => HVal::Int(0),
        },
        "costSize" => match &ctx.event {
            CurrentEvent::ModifyAction(a) => HVal::Int(i32::from(a.cost.total_all())),
            _ => HVal::Int(0),
        },
        "canDeductCost" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::ModifyAction(a) if a.cost.dice_total() > 0
        )),
        "canDeductVoidCost" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::ModifyAction(a) if a.cost.counts[DiceKind::Void as usize] > 0
        )),
        "isFast" => HVal::Bool(match &ctx.event {
            CurrentEvent::ModifyAction(a) => a.is_fast,
            CurrentEvent::Queued(QueuedEventV2::Action { is_fast, .. }) => *is_fast,
            CurrentEvent::Queued(QueuedEventV2::SwitchActive { fast, .. }) => *fast,
            _ => false,
        }),
        "isDiscard" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                reason: DisposeReason::Discard | DisposeReason::Overflow,
                ..
            })
        )),
        "isTuning" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                reason: DisposeReason::ElementalTuning,
                ..
            })
        )),
        "isDamage" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::DamageOrHeal { is_heal: false, .. })
        )),
        "isDiscardOrTuning" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Dispose {
                reason: DisposeReason::Discard
                    | DisposeReason::Overflow
                    | DisposeReason::ElementalTuning,
                ..
            })
        )),
        "isSwitchActive" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Action { action_kind: 0, .. })
                | CurrentEvent::ModifyAction(ModifyActionArg { action_kind: 0, .. })
        )),
        "isPlayCard" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Action { action_kind: 1, .. })
                | CurrentEvent::ModifyAction(ModifyActionArg { action_kind: 1, .. })
        )),
        "isUseSkill" => HVal::Bool(matches!(
            &ctx.event,
            CurrentEvent::Queued(QueuedEventV2::Action {
                action_kind: 2 | 3,
                ..
            }) | CurrentEvent::ModifyAction(ModifyActionArg {
                action_kind: 2 | 3,
                ..
            })
        )),
        "hasElementalType" => {
            let mask = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.dmg_types_mask,
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { dmg_type, .. }) => {
                    1u16 << (*dmg_type as u8)
                }
                _ => 0,
            };
            // Elemental = Cryo(1)..=Dendro(7)
            HVal::Bool((mask & 0b1111_1110) != 0)
        }
        "isSwirl" => {
            let r = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. }) => Some(*reaction),
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    Some(*reaction)
                }
                _ => None,
            };
            HVal::Bool(r.is_some_and(|rx| rx.swirled_element().is_some()))
        }
        "relatedTo" => {
            let dt = DamageKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let r = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. }) => Some(*reaction),
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    Some(*reaction)
                }
                _ => None,
            };
            HVal::Bool(r.is_some_and(|rx| rx.related_to(dt)))
        }
        "getReaction" => {
            let r = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. }) => Some(*reaction),
                CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    Some(*reaction)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { reaction, .. }) => *reaction,
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.hits[..damage_set.count as usize]
                    .iter()
                    .find_map(|h| h.reaction_kind()),
                _ => None,
            };
            match r {
                Some(rx) => HVal::Int(rx as i32),
                None => HVal::Null,
            }
        }
        "hasReaction" => {
            let want = args.first().map(HVal::as_i32);
            let mask = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.reactions_mask,
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. })
                | CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    reaction_to_bit(*reaction)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { reaction, .. }) => {
                    reaction.map_or(0, reaction_to_bit)
                }
                _ => 0,
            };
            match want {
                None => HVal::Bool(mask != 0),
                Some(rv) => {
                    let hit =
                        reaction_from_i32(rv).is_some_and(|rx| (mask & reaction_to_bit(rx)) != 0);
                    HVal::Bool(hit)
                }
            }
        }
        "isReactionRelatedTo" | "hasReactionRelatedTo" => {
            let elem = DamageKind::from_u8(args.first().map_or(0, HVal::as_i32) as u8);
            let mask = match &ctx.event {
                CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) => damage_set.reactions_mask,
                CurrentEvent::Queued(QueuedEventV2::Reaction { reaction, .. })
                | CurrentEvent::Inline(InlineEventArg::ModifyReaction { reaction, .. }) => {
                    reaction_to_bit(*reaction)
                }
                CurrentEvent::Inline(InlineEventArg::ModifyDamage { reaction, .. }) => {
                    reaction.map_or(0, reaction_to_bit)
                }
                _ => 0,
            };
            HVal::Bool((mask & reactions_related_to_elem(elem)) != 0)
        }
        _ => HVal::Null,
    }
}

pub fn reaction_from_i32(v: i32) -> Option<ReactionKind> {
    if v < 0 {
        return None;
    }
    ReactionKind::from_u16(v as u16)
}

pub fn reactions_related_to_elem(elem: DamageKind) -> u32 {
    let mut m = 0u32;
    let check = |r: ReactionKind, cond: bool, mask: &mut u32| {
        if cond {
            *mask |= reaction_to_bit(r);
        }
    };
    check(
        ReactionKind::Melt,
        matches!(elem, DamageKind::Cryo | DamageKind::Pyro),
        &mut m,
    );
    check(
        ReactionKind::Vaporize,
        matches!(elem, DamageKind::Hydro | DamageKind::Pyro),
        &mut m,
    );
    check(
        ReactionKind::Overloaded,
        matches!(elem, DamageKind::Pyro | DamageKind::Electro),
        &mut m,
    );
    check(
        ReactionKind::Superconduct,
        matches!(elem, DamageKind::Cryo | DamageKind::Electro),
        &mut m,
    );
    check(
        ReactionKind::ElectroCharged,
        matches!(elem, DamageKind::Hydro | DamageKind::Electro),
        &mut m,
    );
    check(
        ReactionKind::Frozen,
        matches!(elem, DamageKind::Cryo | DamageKind::Hydro),
        &mut m,
    );
    check(
        ReactionKind::SwirlCryo,
        matches!(elem, DamageKind::Anemo | DamageKind::Cryo),
        &mut m,
    );
    check(
        ReactionKind::SwirlHydro,
        matches!(elem, DamageKind::Anemo | DamageKind::Hydro),
        &mut m,
    );
    check(
        ReactionKind::SwirlPyro,
        matches!(elem, DamageKind::Anemo | DamageKind::Pyro),
        &mut m,
    );
    check(
        ReactionKind::SwirlElectro,
        matches!(elem, DamageKind::Anemo | DamageKind::Electro),
        &mut m,
    );
    check(
        ReactionKind::CrystallizeCryo,
        matches!(elem, DamageKind::Geo | DamageKind::Cryo),
        &mut m,
    );
    check(
        ReactionKind::CrystallizeHydro,
        matches!(elem, DamageKind::Geo | DamageKind::Hydro),
        &mut m,
    );
    check(
        ReactionKind::CrystallizePyro,
        matches!(elem, DamageKind::Geo | DamageKind::Pyro),
        &mut m,
    );
    check(
        ReactionKind::CrystallizeElectro,
        matches!(elem, DamageKind::Geo | DamageKind::Electro),
        &mut m,
    );
    check(
        ReactionKind::Burning,
        matches!(elem, DamageKind::Pyro | DamageKind::Dendro),
        &mut m,
    );
    check(
        ReactionKind::Bloom,
        matches!(elem, DamageKind::Hydro | DamageKind::Dendro),
        &mut m,
    );
    check(
        ReactionKind::Quicken,
        matches!(elem, DamageKind::Electro | DamageKind::Dendro),
        &mut m,
    );
    check(
        ReactionKind::LunarElectroCharged,
        matches!(elem, DamageKind::Hydro | DamageKind::Electro),
        &mut m,
    );
    check(
        ReactionKind::LunarBloom,
        matches!(elem, DamageKind::Hydro | DamageKind::Dendro),
        &mut m,
    );
    check(
        ReactionKind::LunarCrystallizeHydro,
        matches!(elem, DamageKind::Geo | DamageKind::Hydro),
        &mut m,
    );
    m
}

pub fn parse_var_overrides(reg: &RegistryV2, opt: Option<&HVal>) -> Vec<(VarId, i32)> {
    let mut out = Vec::new();
    let Some(HVal::Obj(pairs)) = opt else {
        return out;
    };
    // Support `{ overrideVariables: { k: v } }`, `{ variables: { k: v } }`, or direct `{ k: v }`
    let source = if let Some((_, HVal::Obj(inner))) = pairs
        .iter()
        .find(|(k, _)| *k == "overrideVariables" || *k == "variables")
    {
        inner
    } else {
        pairs
    };
    for (k, v) in source {
        if let Some(vid) = reg.find_var_id(k) {
            out.push((vid, v.as_i32()));
        }
    }
    out
}

/// Return `HVal::Obj` records for defeating `PhaseDamageRecord`s targeting the disposed status's master
/// (supports `:isSelfDisposeCausedByDefeatedHeuristically((e) => ...)` e.g. Nahida's SeedOfSkandha).
pub fn h_defeating_phase_damages(ctx: &EngineCtx<'_>) -> Vec<HVal> {
    let CurrentEvent::Queued(QueuedEventV2::Dispose { entity_area, .. }) = ctx.event else {
        return Vec::new();
    };
    let host = entity_area.host_uid;
    if host.is_none() {
        return Vec::new();
    }
    ctx.state.players[entity_area.who as usize]
        .phase_damage_log
        .iter()
        .filter(|r| r.target_uid == host && (r.flags & 1) != 0)
        .map(|r| {
            let mut rx_list = Vec::new();
            let mut hits = Vec::new();
            for h in r.hits.iter() {
                if h.reaction != 0 {
                    let v = HVal::Int(i32::from(h.reaction));
                    if !rx_list.contains(&v) {
                        rx_list.push(v);
                    }
                }
                hits.push(HVal::Obj(vec![
                    ("type", HVal::Int(i32::from(h.dmg_type))),
                    ("value", HVal::Int(i32::from(h.value))),
                    (
                        "reaction",
                        if h.reaction != 0 {
                            HVal::Int(i32::from(h.reaction))
                        } else {
                            HVal::Null
                        },
                    ),
                ]));
            }
            HVal::Obj(vec![
                ("target", HVal::Uid(r.target_uid)),
                ("value", HVal::Int(i32::from(r.total_value))),
                ("totalValue", HVal::Int(i32::from(r.total_value))),
                ("causeDefeated", HVal::Bool(true)),
                ("reactions", HVal::List(rx_list)),
                ("damages", HVal::List(hits)),
            ])
        })
        .collect()
}

/// Exact upstream `ModifyActionEventArg::isSkillOrTalentOf(character, skillType?)` (`base/skill.ts:432-450`).
fn eval_is_skill_or_talent_of(ctx: &EngineCtx<'_>, args: &[HVal]) -> bool {
    let CurrentEvent::ModifyAction(a) = &ctx.event else {
        return false;
    };
    let arg0 = args.first().unwrap_or(&HVal::Null);
    let want_skill_kind = args.get(1).and_then(|v| match v.as_str() {
        "normal" => Some(SkillKind::Normal),
        "elemental" => Some(SkillKind::Elemental),
        "burst" => Some(SkillKind::Burst),
        "technique" => Some(SkillKind::Technique),
        _ => None,
    });
    if a.action_kind == 2 && a.skill_idx != INVALID_SKILL {
        let sk = &ctx.reg.skills[a.skill_idx as usize];
        if let Some(wk) = want_skill_kind
            && sk.skill_kind != wk
        {
            return false;
        }
        match arg0 {
            HVal::Uid(u) | HVal::UidSnap(u, _) => {
                if a.caller_uid == *u {
                    return true;
                }
                find_entity_info(ctx.reg, ctx.state, *u).is_some_and(|ci| {
                    ci.kind == EntityKind::Character
                        && ctx.reg.characters[ci.def_idx as usize]
                            .declared_skills
                            .contains(&a.skill_idx)
                        && ci.area.who == a.who
                })
            }
            _ => {
                let want_def = arg0.as_u32();
                find_entity_info(ctx.reg, ctx.state, a.caller_uid).is_some_and(|i| {
                    i.kind == EntityKind::Character
                        && ctx.reg.characters[i.def_idx as usize].official_id == want_def
                })
            }
        }
    } else if a.action_kind == 1 && a.card_or_skill_def != INVALID_DEF {
        let ed = &ctx.reg.entities[a.card_or_skill_def as usize];
        if (ed.tags & tag_bit::TALENT) == 0 {
            return false;
        }
        match arg0 {
            HVal::Uid(u) | HVal::UidSnap(u, _) => {
                if a.target_uid == *u {
                    return true;
                }
                // Combat-talent cards targeting active character via `talent_active_chars`
                ed.play_skill != INVALID_SKILL
                    && ctx.state.players[a.who as usize].active_char_uid == *u
                    && find_entity_info(ctx.reg, ctx.state, *u).is_some_and(|ci| {
                        ci.kind == EntityKind::Character
                            && ctx.reg.skills[ed.play_skill as usize]
                                .init_cfg
                                .is_some_and(|ic| ic.talent_active_chars.contains(&ci.def_idx))
                    })
            }
            _ => {
                let want_def = arg0.as_u32();
                ed.play_skill != INVALID_SKILL
                    && ctx.reg.skills[ed.play_skill as usize]
                        .init_cfg
                        .is_some_and(|ic| {
                            ic.talent_active_chars
                                .iter()
                                .any(|&d| ctx.reg.characters[d as usize].official_id == want_def)
                        })
            }
        }
    } else {
        false
    }
}

/// Resolve `:get(val)` — handles `CurrentEvent::SnippetArg(u)` when `val` is `HVal::Event`.
pub fn h_get_entity(ctx: &EngineCtx<'_>, val: &HVal) -> HVal {
    if matches!(val, HVal::Event)
        && let CurrentEvent::SnippetArg(u) = ctx.event
        && u.is_some()
    {
        return HVal::Uid(u);
    }
    val.as_uid().map_or(HVal::Null, HVal::Uid)
}

#[inline]
fn h_obj_key_matches(pk: &str, key: &HVal) -> bool {
    match key {
        HVal::Str(s) => pk == *s,
        HVal::Int(n) => pk.parse::<i32>().ok() == Some(*n),
        HVal::Def(d) | HVal::DefObj(d, _) => pk.parse::<u32>().ok() == Some(*d),
        _ => false,
    }
}

/// JS `key in obj` operator for `HVal::Obj` and `HVal::List`.
pub fn h_in_op(key: &HVal, container: &HVal) -> bool {
    match container {
        HVal::Obj(ps) => ps.iter().any(|(pk, _)| h_obj_key_matches(pk, key)),
        HVal::List(xs) => {
            let idx = key.as_i32();
            idx >= 0 && (idx as usize) < xs.len()
        }
        _ => false,
    }
}

/// Computed property mutation `container[key] = val` for both `HVal::List` and `HVal::Obj`.
pub fn h_set_index(container: &mut HVal, key: &HVal, val: HVal) {
    match container {
        HVal::List(xs) => {
            let idx = key.as_i32();
            if idx >= 0 && (idx as usize) < xs.len() {
                xs[idx as usize] = val;
            }
        }
        HVal::Obj(ps) => {
            if let Some(p) = ps.iter_mut().find(|(pk, _)| h_obj_key_matches(pk, key)) {
                p.1 = val;
            } else if let HVal::Str(s) = *key {
                ps.push((s, val));
            }
        }
        _ => {}
    }
}

/// Exact upstream `SkillContext::isInInitialPile(card, who)` (`skill_context.ts:548-552`),
/// respecting snapshot `DefIdx` on `HVal::UidSnap`.
pub fn h_is_in_initial_pile(ctx: &EngineCtx<'_>, who: u8, val: &HVal) -> bool {
    match val {
        HVal::UidSnap(_, didx) => ctx.state.players[who as usize]
            .initial_pile_defs
            .as_slice()
            .contains(didx),
        HVal::Uid(u) => ctx.is_in_initial_pile(who, *u),
        HVal::Def(id) | HVal::DefObj(id, false) => ctx.reg.find_entity(*id).is_some_and(|didx| {
            ctx.state.players[who as usize]
                .initial_pile_defs
                .as_slice()
                .contains(&didx)
        }),
        _ => false,
    }
}

/// Exact upstream `SkillContext::drawCards(countOrCard, opt)` (`skill_context.ts:1430-1509`).
pub fn h_draw_cards(ctx: &mut EngineCtx<'_>, count_or_card: &HVal, opt: &HVal) -> HVal {
    match count_or_card {
        HVal::Uid(u) | HVal::UidSnap(u, _) => {
            let who = find_entity_info(ctx.reg, ctx.state, *u).map_or(ctx.self_who, |i| i.area.who);
            if ctx.draw_specific_card(who, *u) {
                HVal::List(vec![HVal::Uid(*u)])
            } else {
                HVal::List(Vec::new())
            }
        }
        HVal::List(xs) => {
            let mut out = Vec::new();
            for x in xs {
                if let Some(u) = x.as_uid() {
                    let who = find_entity_info(ctx.reg, ctx.state, u)
                        .map_or(ctx.self_who, |i| i.area.who);
                    if ctx.draw_specific_card(who, u) {
                        out.push(HVal::Uid(u));
                    }
                }
            }
            HVal::List(out)
        }
        _ => {
            let count = count_or_card.as_i32().max(0) as usize;
            let who = match opt.get_obj_field("who").unwrap_or(opt) {
                HVal::Str("opp") => ctx.self_who ^ 1,
                HVal::Str("my") => ctx.self_who,
                HVal::Player(w) => *w,
                HVal::Int(n) => (*n & 1) as u8,
                _ => ctx.self_who,
            };
            let with_type = opt.get_obj_field("withType").and_then(|v| match v {
                HVal::Str(s) if !s.is_empty() => Some(*s),
                _ => None,
            });
            let with_tag = opt.get_obj_field("withTag").and_then(|v| match v {
                HVal::Str(s) if !s.is_empty() => Some(tag_str_to_bit(s)),
                _ => None,
            });
            let with_one_of_tag = opt.get_obj_field("withOneOfTag").and_then(|v| match v {
                HVal::List(xs) => {
                    let mut mask = 0u64;
                    for x in xs {
                        mask |= tag_str_to_bit(x.as_str());
                    }
                    Some(mask)
                }
                _ => None,
            });
            let with_definition = opt.get_obj_field("withDefinition").and_then(|v| {
                let id = v.as_u32();
                if id != 0 { Some(id) } else { None }
            });
            let with_attachment = opt.get_obj_field("withAttachment").and_then(|v| {
                let id = v.as_u32();
                if id != 0 { Some(id) } else { None }
            });

            if with_type.is_none()
                && with_tag.is_none()
                && with_one_of_tag.is_none()
                && with_definition.is_none()
                && with_attachment.is_none()
            {
                let d = ctx.draw_cards(who, count);
                return HVal::List(d.iter().map(|&u| HVal::Uid(u)).collect());
            }

            let mut drawn = Vec::with_capacity(count);
            for _ in 0..count {
                let mut cands = Vec::new();
                let p = &ctx.state.players[who as usize];
                for c in p.pile.iter() {
                    let ed = &ctx.reg.entities[c.def_idx as usize];
                    if let Some(wt) = with_type
                        && entity_kind_to_str(ed.kind) != wt
                    {
                        continue;
                    }
                    if let Some(mask) = with_one_of_tag
                        && (ed.tags & mask) == 0
                    {
                        continue;
                    }
                    if let Some(did) = with_definition
                        && ed.official_id != did
                    {
                        continue;
                    }
                    if let Some(tb) = with_tag
                        && (ed.tags & tb) == 0
                    {
                        continue;
                    }
                    if let Some(aid) = with_attachment {
                        let has_att = p.attachments.iter().any(|a| {
                            a.host_uid == c.uid
                                && ctx.reg.entities[a.def_idx as usize].official_id == aid
                        });
                        if !has_att {
                            continue;
                        }
                    }
                    cands.push(c.uid);
                }
                if cands.is_empty() {
                    break;
                }
                let idx = ctx.state.rng.next_bound(cands.len());
                let chosen = cands[idx];
                ctx.draw_specific_card(who, chosen);
                drawn.push(HVal::Uid(chosen));
            }
            HVal::List(drawn)
        }
    }
}

/// Build `:skillInfo` runtime object including `requestBy` (e.g. `LightningStiletto` -> `StellarRestoration`).
pub fn h_skill_info(ctx: &EngineCtx<'_>) -> HVal {
    let req_by = if ctx.skill_ref.request_by_caller_uid.is_some() {
        let caller_val = if ctx.skill_ref.request_by_owner_kind != EntityKind::Character
            && ctx.skill_ref.request_by_caller_def != INVALID_DEF
        {
            HVal::UidSnap(
                ctx.skill_ref.request_by_caller_uid,
                ctx.skill_ref.request_by_caller_def,
            )
        } else {
            HVal::Uid(ctx.skill_ref.request_by_caller_uid)
        };
        HVal::Obj(vec![("caller", caller_val)])
    } else {
        HVal::Null
    };
    HVal::Obj(vec![
        ("caller", HVal::Uid(ctx.self_uid)),
        (
            "definition",
            HVal::DefObj(
                ctx.reg.skills[ctx.skill_ref.skill_idx as usize].official_id,
                false,
            ),
        ),
        ("requestBy", req_by),
    ])
}

/// Map an `HVal` key (string or small integer, e.g. card dice cost `0..=32`) to a `&'static str`
/// for `Object.groupBy` without heap allocation.
pub fn h_key_to_static_str(val: &HVal) -> &'static str {
    const NUM_STRS: [&str; 33] = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
        "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
        "32",
    ];
    match val {
        HVal::Str(s) => s,
        HVal::Int(n) if *n >= 0 && (*n as usize) < NUM_STRS.len() => NUM_STRS[*n as usize],
        _ => "",
    }
}

/// Sort `Object.groupBy` keys per ES6 `[[OwnPropertyKeys]]` (non-negative array indices ascending first).
pub fn h_sort_group_keys(groups: &mut [(&'static str, HVal)]) {
    groups.sort_by(
        |(a, _), (b, _)| match (a.parse::<u32>(), b.parse::<u32>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb),
            (Ok(_), Err(_)) => std::cmp::Ordering::Less,
            (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
            (Err(_), Err(_)) => std::cmp::Ordering::Equal,
        },
    );
}
