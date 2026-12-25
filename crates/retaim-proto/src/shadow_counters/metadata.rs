// SPDX-License-Identifier: AGPL-3.0-or-later
//! v7.3 protocol evidence routes. These describe unexposed bookkeeping;
//! the rules engine remains authoritative for actual trigger execution.
use super::*;

pub(super) const DOMAIN: i32 = 122041;
pub(super) const STORED_DICE: i32 = 321011;
pub(super) const NORMAL_PAIR: i32 = 115171;
pub(super) const PLAYED_REFERENCE: i32 = 303184;
pub(super) const HIDDEN_DURATION: i32 = 111141;
pub(super) const PEARL: i32 = 124032;
pub(super) const PEARL_TALENT: i32 = 224031;
pub(super) const SWIRL_STATUS: i32 = 115071;
pub(super) const DISCARD_SLOTS: i32 = 300012;
pub(super) const DUAL_OUTPUT: i32 = 312020;

pub(super) fn per_round(var: u8) -> bool {
    matches!(
        var,
        VAR_USAGEPERROUND | VAR_USAGEPERROUND1 | VAR_USAGEPERROUND2
    )
}

pub(super) fn skill_update(s: &pb::SkillUsedEm, trigger: &str) -> Option<(u8, Option<i32>)> {
    match (s.caller_definition_id, trigger) {
        (111121, "onHandCardInserted") => Some((VAR_LEVEL, Some(1))),
        (323008, "onPlayCard") => Some((VAR_CARDPLAYED, Some(1))),
        (323008, "onActionPhase") => Some((VAR_CARDPLAYED, None)),
        (116140, "onDamageOrHeal") if s.skill_definition_id == 116140 => {
            Some((VAR_FEROCITY, Some(1)))
        }
        _ => None,
    }
}

pub(super) fn revival_armor(def: u32, variable: u8) -> Option<i32> {
    match (def, variable) {
        (2203, VAR_WATERYREBIRTHTRIGGERED) => Some(122031),
        (2302, VAR_FIERYREBIRTHTRIGGERED) => Some(123022),
        _ => None,
    }
}

pub(super) fn summon(id: i32) -> bool {
    REG.find_entity(id as u32).is_some_and(|i| {
        REG.entities[i as usize].kind == retaim_core::v2::types::EntityKind::Summon
    })
}

/// Inline hooks do not emit SkillUsed. Match public evidence from the
/// pre-hit board; these are estimates, never inputs to the live policy.
pub(super) fn inline_counter(
    e: &pb::EntityState,
    p: &pb::PlayerState,
    master: Option<&pb::CharacterState>,
    target: Option<&pb::CharacterState>,
    d: &pb::DamageEm,
    own: bool,
    cast: Option<Cast>,
) -> Option<u8> {
    let damage = D::from_u8(d.damage_type as u8);
    if matches!(damage, D::Heal | D::Piercing) {
        return None;
    }
    let holder = master.is_some_and(|c| c.id == d.source_id);
    let via = own && cast.is_some();
    let normal = via && cast.is_some_and(|s| s.normal);
    let reaction = ReactionKind::from_u16(d.reaction_type as u16);
    let related = |element| reaction.is_some_and(|r| r.related_to(element));
    let active = |c: &pb::CharacterState| Some(c.id) == p.active_character_id;
    let has = |c: &pb::CharacterState, id| c.entity.iter().any(|v| v.definition_id == id);
    let key = match e.definition_id {
        330016 if own && reaction.is_some() => VAR_USAGEPERROUND,
        303102 if own && related(D::Anemo) => VAR_USAGEPERROUND,
        214012
            if own
                && related(D::Electro)
                && p.summon
                    .iter()
                    .any(|v| matches!(v.definition_id, 114011 | 114012)) =>
        {
            VAR_USAGEPERROUND
        }
        311104 if via && reaction.is_some() => VAR_USAGEPERROUND,
        312038
            if own
                && (reaction == Some(ReactionKind::Burning) || d.source_definition_id == 115) =>
        {
            VAR_USAGEPERROUND
        }
        116095
            if own
                && damage == D::Geo
                && matches!(d.source_definition_id, 1609 | 116091..=116095) =>
        {
            VAR_USAGEPERROUND
        }
        216031
            if own
                && master.is_some_and(|c| c.health >= 7)
                && (d.source_definition_id == 1603
                    || (damage == D::Geo && summon(d.source_definition_id))) =>
        {
            VAR_USAGEPERROUND
        }
        215141
            if own
                && master.is_some_and(active)
                && matches!(damage, D::Cryo | D::Hydro | D::Pyro | D::Electro) =>
        {
            VAR_USAGEPERROUND
        }
        303071
            if own
                && matches!(damage, D::Pyro | D::Geo)
                && p.combat_status
                    .iter()
                    .chain(p.character.iter().flat_map(|c| &c.entity))
                    .any(|v| {
                        REG.find_entity(v.definition_id as u32)
                            .is_some_and(|i| REG.entities[i as usize].tags & tag_bit::SHIELD != 0)
                    }) =>
        {
            VAR_USAGEPERROUND
        }
        112042 if via && holder && target.is_some_and(|c| has(c, 112043)) => VAR_USAGEPERROUND,
        214041
            if holder
                && cast.is_some_and(|s| s.skill == 14042)
                && master.is_some_and(|c| {
                    c.entity
                        .iter()
                        .any(|v| v.definition_id == 114041 && v.variable_value.unwrap_or(0) >= 2)
                }) =>
        {
            VAR_USAGEPERROUND
        }
        226051 if via && cast.is_some_and(|s| s.plunging) => VAR_USAGEPERROUND,
        312044 if holder && cast.is_some_and(|s| s.charged) => VAR_USAGEPERROUND,
        312045 if holder && normal && p.character.iter().filter(|c| !c.defeated).count() == 1 => {
            VAR_USAGEPERROUND1
        }
        311508 if holder && normal && e.variable_value.unwrap_or(0) >= 12 => VAR_USAGEPERROUND1,
        123031 if master.is_some_and(|c| c.id == d.target_id && c.energy > 0) => VAR_USAGEPERROUND,
        // A zero hit can have been fully absorbed before Ushi's barrier
        // runs. Do not spend it when a competing reducer was present.
        116051
            if target.is_some_and(active)
                && (d.value > 0
                    || !p
                        .combat_status
                        .iter()
                        .chain(target.into_iter().flat_map(|c| &c.entity))
                        .chain(&p.summon)
                        .any(|other| {
                            other.id != e.id
                                && REG
                                    .find_entity(other.definition_id as u32)
                                    .is_some_and(|i| {
                                        REG.entities[i as usize].tags
                                            & (tag_bit::BARRIER | tag_bit::SHIELD)
                                            != 0
                                    })
                        })) =>
        {
            VAR_USAGE
        }
        111164 | 303053 | 303112 if holder && via => VAR_USAGE,
        302204 if via => VAR_USAGE,
        303132 if holder && via && related(D::Pyro) => VAR_USAGE,
        303220 if holder && normal => VAR_USAGE,
        111072 if normal && damage == D::Cryo => VAR_NOUSAGEEFFECT,
        _ => return None,
    };
    Some(key)
}
