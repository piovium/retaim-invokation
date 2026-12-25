// SPDX-License-Identifier: AGPL-3.0-or-later
//! v7.3 protocol evidence routes. These describe unexposed bookkeeping;
//! the rules engine remains authoritative for actual trigger execution.
use super::*;

pub(super) const STORED_DICE: i32 = 321011;
pub(super) const HIDDEN_DURATION: i32 = 111141;
pub(super) const PEARL: i32 = 124032;
pub(super) const PEARL_TALENT: i32 = 224031;
pub(super) const DISCARD_SLOTS: i32 = 300012;
pub(super) const PYRO_SCORPION: i32 = 123031;
pub(super) const SCORPION_BLESSING: i32 = 123032;
pub(super) const ECHOES_OF_AN_OFFERING: i32 = 312020;
pub(super) const FUUFUU_WINDWHEEL: i32 = 115071;
pub(super) const SAYU_DASH: i32 = 15072;
pub(super) const DEEP_DEVOURERS_DOMAIN: i32 = 122041;
pub(super) const QUICK_KNIT: i32 = 332012;
pub(super) const FRIENDLY_COMPANION: i32 = 116146;

pub(super) fn aura_to_sayu_swirled(aura: i32) -> i32 {
    match aura {
        x if x == pb::AuraType::Cryo as i32 || x == pb::AuraType::CryoDendro as i32 => {
            D::Cryo as i32
        }
        x if x == pb::AuraType::Hydro as i32 => D::Hydro as i32,
        x if x == pb::AuraType::Pyro as i32 => D::Pyro as i32,
        x if x == pb::AuraType::Electro as i32 => D::Electro as i32,
        _ => D::Anemo as i32,
    }
}

pub(super) fn per_round(var: u8) -> bool {
    matches!(
        var,
        VAR_USAGEPERROUND | VAR_USAGEPERROUND1 | VAR_USAGEPERROUND2
    )
}

pub(super) fn summon(id: i32) -> bool {
    REG.find_entity(id as u32).is_some_and(|i| {
        REG.entities[i as usize].kind == retaim_core::v2::types::EntityKind::Summon
    })
}

/// Inline hooks do not emit SkillUsed. Match public evidence from the
/// pre-hit board. Search re-encodes the resulting shadow.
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
    // Upstream `increaseDamage` checks `!isDebuff` (`source.who !== target.who`).
    let hostile = target.is_some_and(|t| !p.character.iter().any(|c| c.id == t.id));
    // `on increaseDamage` fires on reaction/Swirl splash too; `on increaseSkillDamage`
    // only certifies `fromReaction === null` (`d.is_skill_main_damage`).
    let cast_any = cast;
    let normal_any = own && cast_any.is_some_and(|s| s.normal);
    let cast_main = cast.filter(|_| d.is_skill_main_damage);
    let via = own && cast_main.is_some();
    let reaction = ReactionKind::from_u16(d.reaction_type as u16);
    let related = |element| reaction.is_some_and(|r| r.related_to(element));
    let active = |c: &pb::CharacterState| Some(c.id) == p.active_character_id;
    let has = |c: &pb::CharacterState, id| c.entity.iter().any(|v| v.definition_id == id);
    let key = match e.definition_id {
        330016 if own && hostile && reaction.is_some() => VAR_USAGEPERROUND,
        303102 if own && hostile && related(D::Anemo) => VAR_USAGEPERROUND,
        214012
            if own
                && hostile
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
                && hostile
                && (reaction == Some(ReactionKind::Burning) || d.source_definition_id == 115) =>
        {
            VAR_USAGEPERROUND
        }
        116095
            if own
                && hostile
                && damage == D::Geo
                && matches!(d.source_definition_id, 1609 | 116091..=116096) =>
        {
            VAR_USAGEPERROUND
        }
        216031
            if own
                && hostile
                && master.is_some_and(|c| c.health >= 7)
                && (d.source_definition_id == 1603
                    || (damage == D::Geo && summon(d.source_definition_id))) =>
        {
            VAR_USAGEPERROUND
        }
        215141
            if own
                && hostile
                && master.is_some_and(active)
                && matches!(damage, D::Cryo | D::Hydro | D::Pyro | D::Electro) =>
        {
            VAR_USAGEPERROUND
        }
        303071
            if own
                && hostile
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
                && cast_main.is_some_and(|s| s.skill == 14042)
                && master.is_some_and(|c| {
                    c.entity
                        .iter()
                        .any(|v| v.definition_id == 114041 && v.variable_value.unwrap_or(0) >= 2)
                }) =>
        {
            VAR_USAGEPERROUND
        }
        226051 if via && cast_main.is_some_and(|s| s.plunging) => VAR_USAGEPERROUND,
        312044 if holder && cast_main.is_some_and(|s| s.charged) => VAR_USAGEPERROUND,
        312045
            if holder
                && hostile
                && normal_any
                && p.character.iter().filter(|c| !c.defeated).count() == 1 =>
        {
            VAR_USAGEPERROUND1
        }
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
                                        let def = &REG.entities[i as usize];
                                        (def.tags & (tag_bit::BARRIER | tag_bit::SHIELD) != 0)
                                            || (def.listen_mask & TriggerOn::ModifyDamage3.bit()
                                                != 0)
                                    })
                        })) =>
        {
            VAR_USAGE
        }
        111072 if hostile && normal_any && damage == D::Cryo => REG.find_var_id("noUsageEffect")?,
        _ => return None,
    };
    Some(key)
}
