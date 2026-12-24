// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Exact 1:1 port of upstream `PrimitiveOperations` + `EventBatch` (`packages/core/src/engine/`).
// ZERO hardcoded card `official_id` special cases; only the universal `commons.gts` mechanic defs.

use super::defs::*;
use super::generated::meta::{
    VAR_ALIVE, VAR_AURA, VAR_ENERGY, VAR_HEALTH, VAR_MAXENERGY, VAR_MAXHEALTH,
};
use super::state::*;
use super::types::*;

/// Recompute a player's `listen_mask` (exact union over player's OWN live entities, respecting
/// `hand_listen_mask` / `pile_listen_mask` so dormant hand/pile cards NEVER pollute trigger bits)
/// and `hand_pile_listen_mask` (for O(1) skipping of hand/pile/attachment scans in `collect_all_skills_v2`).
pub fn recompute_listen_mask_v2(reg: &RegistryV2, state: &mut GameStateV2, who: u8) {
    let mut mask = 0u64;
    let mut hp_mask = 0u64;
    let p = &mut state.players[who as usize];
    for ch in &p.characters {
        mask |= reg.characters[ch.def_idx as usize].listen_mask;
        for ce in ch.entities.iter() {
            mask |= reg.entities[ce.def_idx as usize].listen_mask;
        }
    }
    for cs in p.combat_statuses.iter() {
        mask |= reg.entities[cs.def_idx as usize].listen_mask;
    }
    for sm in p.summons.iter() {
        mask |= reg.entities[sm.def_idx as usize].listen_mask;
    }
    for sp in p.supports.iter() {
        mask |= reg.entities[sp.def_idx as usize].listen_mask;
    }
    for hc in p.hands.iter() {
        let m = reg.entities[hc.def_idx as usize].hand_listen_mask;
        mask |= m;
        hp_mask |= m;
    }
    for pc in p.pile.iter() {
        let m = reg.entities[pc.def_idx as usize].pile_listen_mask;
        mask |= m;
        hp_mask |= m;
    }
    for att in p.attachments.iter() {
        let m = reg.entities[att.def_idx as usize].listen_mask;
        mask |= m;
        hp_mask |= m;
    }
    p.listen_mask = mask;
    p.hand_pile_listen_mask = hp_mask;
    p.listen_dirty = false;
}

#[inline]
pub fn ensure_listen_masks(reg: &RegistryV2, state: &mut GameStateV2) {
    if state.players[0].listen_dirty {
        recompute_listen_mask_v2(reg, state, 0);
    }
    if state.players[1].listen_dirty {
        recompute_listen_mask_v2(reg, state, 1);
    }
}

/// Find the slot index of `var_id` inside `var_configs`.
#[inline(always)]
pub fn find_var_slot(configs: &[VarConfig], var_id: VarId) -> Option<usize> {
    configs.iter().position(|vc| vc.var_id == var_id)
}

/// Read any entity variable by `(uid, var_id)` across all live and same-turn removed entities.
/// Scans on-stage zones + hands + attachments of both players before pile / removed_entities.
pub fn get_var_raw(reg: &RegistryV2, state: &GameStateV2, uid: Uid, var_id: VarId) -> Option<i32> {
    for p in &state.players {
        for ch in &p.characters {
            if ch.uid == uid {
                let cdef = &reg.characters[ch.def_idx as usize];
                let slot = find_var_slot(cdef.var_configs, var_id)?;
                // Core character vars are stored in fast fields; non-core in extra_vars
                return Some(read_char_var(reg, ch, var_id, slot));
            }
            for ce in ch.entities.iter() {
                if ce.uid == uid {
                    let slot =
                        find_var_slot(reg.entities[ce.def_idx as usize].var_configs, var_id)?;
                    return ce.vars.get(slot).copied();
                }
            }
        }
        for cs in p.combat_statuses.iter() {
            if cs.uid == uid {
                let slot = find_var_slot(reg.entities[cs.def_idx as usize].var_configs, var_id)?;
                return cs.vars.get(slot).copied();
            }
        }
        for sm in p.summons.iter() {
            if sm.uid == uid {
                let slot = find_var_slot(reg.entities[sm.def_idx as usize].var_configs, var_id)?;
                return sm.vars.get(slot).copied();
            }
        }
        for sp in p.supports.iter() {
            if sp.uid == uid {
                let slot = find_var_slot(reg.entities[sp.def_idx as usize].var_configs, var_id)?;
                return sp.vars.get(slot).copied();
            }
        }
        for hc in p.hands.iter() {
            if hc.uid == uid {
                let slot = find_var_slot(reg.entities[hc.def_idx as usize].var_configs, var_id)?;
                return hc.vars.get(slot).copied();
            }
        }
        for att in p.attachments.iter() {
            if att.uid == uid {
                let slot = find_var_slot(reg.entities[att.def_idx as usize].var_configs, var_id)?;
                return (slot == 0).then_some(att.layer);
            }
        }
    }
    for p in &state.players {
        for pc in p.pile.iter() {
            if pc.uid == uid {
                let slot = find_var_slot(reg.entities[pc.def_idx as usize].var_configs, var_id)?;
                return pc.vars.get(slot).copied();
            }
        }
        for rem in p.removed_entities.iter() {
            if rem.uid == uid {
                let slot = find_var_slot(reg.entities[rem.def_idx as usize].var_configs, var_id)?;
                return rem.vars.get(slot).copied();
            }
        }
    }
    None
}

/// Helper: read character variable by integer `VarId` (fast core fields + extra_vars, zero string ops).
#[inline(always)]
fn read_char_var(reg: &RegistryV2, ch: &CharInst, var_id: VarId, cfg_slot: usize) -> i32 {
    match var_id {
        VAR_HEALTH => ch.hp,
        VAR_MAXHEALTH => ch.max_hp,
        VAR_ENERGY => ch.energy,
        VAR_MAXENERGY => ch.max_energy,
        VAR_ALIVE => i32::from(ch.alive),
        VAR_AURA => ch.aura as i32,
        _ => {
            // Map non-core var config index into extra_vars[0..4]
            let cdef = &reg.characters[ch.def_idx as usize];
            let extra_idx = cdef.var_configs[..cfg_slot]
                .iter()
                .filter(|vc| !is_core_char_var_id(vc.var_id))
                .count();
            ch.extra_vars.get(extra_idx).copied().unwrap_or(0)
        }
    }
}

#[inline(always)]
pub const fn is_core_char_var_id(var_id: VarId) -> bool {
    matches!(
        var_id,
        VAR_HEALTH | VAR_MAXHEALTH | VAR_ENERGY | VAR_MAXENERGY | VAR_ALIVE | VAR_AURA
    )
}

#[inline(always)]
pub fn is_core_char_var_name(name: &str) -> bool {
    matches!(
        name,
        "health" | "maxHealth" | "energy" | "maxEnergy" | "alive" | "aura"
    )
}

/// Mutate an entity variable directly (clamped to `[lower, upper]`), returning `(old, new, area)`.
pub fn write_var_raw(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    uid: Uid,
    var_id: VarId,
    new_val: i32,
) -> Option<(i32, i32, EntityArea)> {
    for who in 0..2u8 {
        let p = &mut state.players[who as usize];
        for ch in &mut p.characters {
            if ch.uid == uid {
                let cdef = &reg.characters[ch.def_idx as usize];
                let slot = find_var_slot(cdef.var_configs, var_id)?;
                let vc = cdef.var_configs[slot];
                let clamped = new_val.clamp(vc.lower, vc.upper);
                let old = read_char_var(reg, ch, var_id, slot);
                match var_id {
                    VAR_HEALTH => ch.hp = clamped,
                    VAR_MAXHEALTH => ch.max_hp = clamped,
                    VAR_ENERGY => ch.energy = clamped,
                    VAR_MAXENERGY => ch.max_energy = clamped,
                    VAR_ALIVE => ch.alive = clamped != 0,
                    VAR_AURA => ch.aura = AuraKind::from_u8(clamped as u8),
                    _ => {
                        let extra_idx = cdef.var_configs[..slot]
                            .iter()
                            .filter(|c| !is_core_char_var_id(c.var_id))
                            .count();
                        if let Some(cell) = ch.extra_vars.get_mut(extra_idx) {
                            *cell = clamped;
                        }
                    }
                }
                return Some((
                    old,
                    clamped,
                    EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                ));
            }
            for ce in ch.entities.iter_mut() {
                if ce.uid == uid {
                    let edef = &reg.entities[ce.def_idx as usize];
                    let slot = find_var_slot(edef.var_configs, var_id)?;
                    let vc = edef.var_configs[slot];
                    let clamped = new_val.clamp(vc.lower, vc.upper);
                    let old = ce.vars[slot];
                    ce.vars[slot] = clamped;
                    return Some((
                        old,
                        clamped,
                        EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: ch.uid,
                        },
                    ));
                }
            }
        }
        for cs in p.combat_statuses.iter_mut() {
            if cs.uid == uid {
                let edef = &reg.entities[cs.def_idx as usize];
                let slot = find_var_slot(edef.var_configs, var_id)?;
                let vc = edef.var_configs[slot];
                let clamped = new_val.clamp(vc.lower, vc.upper);
                let old = cs.vars[slot];
                cs.vars[slot] = clamped;
                return Some((
                    old,
                    clamped,
                    EntityArea {
                        who,
                        kind: AreaKind::CombatStatuses,
                        host_uid: Uid::NONE,
                    },
                ));
            }
        }
        for sm in p.summons.iter_mut() {
            if sm.uid == uid {
                let edef = &reg.entities[sm.def_idx as usize];
                let slot = find_var_slot(edef.var_configs, var_id)?;
                let vc = edef.var_configs[slot];
                let clamped = new_val.clamp(vc.lower, vc.upper);
                let old = sm.vars[slot];
                sm.vars[slot] = clamped;
                return Some((
                    old,
                    clamped,
                    EntityArea {
                        who,
                        kind: AreaKind::Summons,
                        host_uid: Uid::NONE,
                    },
                ));
            }
        }
        for sp in p.supports.iter_mut() {
            if sp.uid == uid {
                let edef = &reg.entities[sp.def_idx as usize];
                let slot = find_var_slot(edef.var_configs, var_id)?;
                let vc = edef.var_configs[slot];
                let clamped = new_val.clamp(vc.lower, vc.upper);
                let old = sp.vars[slot];
                sp.vars[slot] = clamped;
                return Some((
                    old,
                    clamped,
                    EntityArea {
                        who,
                        kind: AreaKind::Supports,
                        host_uid: Uid::NONE,
                    },
                ));
            }
        }
        for hc in p.hands.iter_mut() {
            if hc.uid == uid {
                let edef = &reg.entities[hc.def_idx as usize];
                let slot = find_var_slot(edef.var_configs, var_id)?;
                let vc = edef.var_configs[slot];
                let clamped = new_val.clamp(vc.lower, vc.upper);
                let old = *hc.vars.get(slot)?;
                hc.vars[slot] = clamped;
                return Some((
                    old,
                    clamped,
                    EntityArea {
                        who,
                        kind: AreaKind::Hands,
                        host_uid: Uid::NONE,
                    },
                ));
            }
        }
        for pc in p.pile.iter_mut() {
            if pc.uid == uid {
                let edef = &reg.entities[pc.def_idx as usize];
                let slot = find_var_slot(edef.var_configs, var_id)?;
                let vc = edef.var_configs[slot];
                let clamped = new_val.clamp(vc.lower, vc.upper);
                let old = *pc.vars.get(slot)?;
                pc.vars[slot] = clamped;
                return Some((
                    old,
                    clamped,
                    EntityArea {
                        who,
                        kind: AreaKind::Pile,
                        host_uid: Uid::NONE,
                    },
                ));
            }
        }
        for att_idx in 0..p.attachments.len() {
            if p.attachments.as_slice()[att_idx].uid == uid {
                let def_idx = p.attachments.as_slice()[att_idx].def_idx;
                let host_uid = p.attachments.as_slice()[att_idx].host_uid;
                let edef = &reg.entities[def_idx as usize];
                let slot = find_var_slot(edef.var_configs, var_id)?;
                if slot == 0 {
                    let vc = edef.var_configs[0];
                    let clamped = new_val.clamp(vc.lower, vc.upper);
                    let host_kind = if p.hands.iter().any(|c| c.uid == host_uid) {
                        AreaKind::Hands
                    } else if p.pile.iter().any(|c| c.uid == host_uid) {
                        AreaKind::Pile
                    } else {
                        AreaKind::RemovedEntities
                    };
                    let att = &mut p.attachments.as_mut_slice()[att_idx];
                    let old = att.layer;
                    att.layer = clamped;
                    return Some((
                        old,
                        clamped,
                        EntityArea {
                            who,
                            kind: host_kind,
                            host_uid,
                        },
                    ));
                }
            }
        }
    }
    None
}

/// Exact upstream `applyAttachmentModifications` (`packages/core/src/utils.ts:947-1025`).
/// Applies cost increases/decreases FIRST, then `ChangeCostType` (e.g. Empowerment `206` -> Void) LAST!
pub fn effective_card_cost(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    card_uid: Uid,
    card_def: DefIdx,
) -> (ExactCost, DiceKind, bool, bool) {
    let edef = &reg.entities[card_def as usize];
    let mut cost = if edef.play_skill != INVALID_SKILL {
        reg.skills[edef.play_skill as usize]
            .init_cfg
            .map_or(ExactCost::ZERO, |c| c.required_cost)
    } else {
        ExactCost::ZERO
    };
    let mut tuning_target = DiceKind::Void; // Void means "active char element"
    let mut disable_tuning = (edef.flags & ent_flag::DISABLE_TUNING) != 0;
    let mut effectless = false;
    let mut change_cost_type: Option<DiceKind> = None;

    let p = &state.players[who as usize];
    if !p.attachments.is_empty() {
        for att in p.attachments.iter() {
            if att.host_uid != card_uid {
                continue;
            }
            for m in reg.entities[att.def_idx as usize].attachment_mods {
                match *m {
                    AttachmentMod::IncreaseCostByLayer => {
                        cost.append_cost(att.layer.max(0) as u8);
                    }
                    AttachmentMod::DecreaseCostByLayer => {
                        cost.deduct_omni(att.layer.max(0) as u8);
                    }
                    AttachmentMod::ChangeCostType(to_type) => {
                        change_cost_type = Some(to_type);
                    }
                    AttachmentMod::ChangeTuningTarget(to_type) => {
                        tuning_target = to_type;
                    }
                    AttachmentMod::DisableTuning => {
                        disable_tuning = true;
                    }
                    AttachmentMod::MakeEffectless => {
                        effectless = true;
                    }
                }
            }
        }
    }
    if let Some(to_type) = change_cost_type {
        let total = cost.dice_total();
        cost.deduct_all_dice();
        cost.add(to_type, total);
    }
    (cost, tuning_target, disable_tuning, effectless)
}

/// Compute initial variables for a newly created entity or override merge (`utils.ts:getInsertedStateVariables`).
pub fn compute_inserted_vars<const N: usize>(
    configs: &[VarConfig],
    existing: Option<&[i32]>,
    overrides: &[(VarId, i32)],
    modify_overridden_only: bool,
) -> [i32; N] {
    let mut out = [0i32; N];
    for (slot, vc) in configs.iter().enumerate().take(N) {
        let ov = overrides
            .iter()
            .find(|(vid, _)| *vid == vc.var_id)
            .map(|(_, v)| *v);
        let val = match existing {
            None => ov.unwrap_or(vc.initial),
            Some(old_vars) => {
                let old = old_vars[slot];
                if modify_overridden_only && ov.is_none() {
                    old
                } else {
                    match vc.recreate {
                        RecreateBehavior::Keep => old,
                        RecreateBehavior::Overwrite => ov.unwrap_or(vc.initial),
                        RecreateBehavior::Default | RecreateBehavior::TakeMax => {
                            old.max(ov.unwrap_or(vc.initial))
                        }
                        RecreateBehavior::Append { limit, value } => {
                            // Exact upstream parity: if old > limit, do NOT lower it!
                            if old > limit {
                                old
                            } else {
                                let add = ov.unwrap_or(value);
                                (old.saturating_add(add)).min(limit)
                            }
                        }
                    }
                }
            }
        };
        out[slot] = val.clamp(vc.lower, vc.upper);
    }
    out
}

/// Exact upstream `shouldEnterOverride` (`packages/core/src/utils.ts`):
/// Applies to status, combatStatus, summon, equipment, attachment (NOT character or support).
#[inline(always)]
pub const fn should_enter_override(kind: EntityKind) -> bool {
    matches!(
        kind,
        EntityKind::Status
            | EntityKind::CombatStatus
            | EntityKind::Summon
            | EntityKind::Equipment
            | EntityKind::Attachment
    )
}

/// Exact upstream `EventBatch::recordDamage` + `ceil` damage formula (`primitive_operations.ts:483-503`).
#[inline]
pub fn finalize_modified_damage(
    base_value: i32,
    increased: i32,
    multiplied: i32,
    divider: i32,
    decreased: i32,
) -> i32 {
    let pre = base_value + increased;
    let mult = if multiplied == 0 { 1 } else { multiplied };
    let div = divider.max(1);
    // Exact upstream `Math.ceil((base + increased) * (mult / div))`
    let num = pre * mult;
    let scaled = if num >= 0 {
        (num + div - 1) / div
    } else {
        num / div
    };
    (scaled - decreased).max(0)
}

/// Exact upstream `defeatCharacter` (`primitive_operations.ts`):
/// sets `alive = false`, resets `energy/specialEnergy = 0`, `aura = None`, `has_defeated = true`,
/// removes `round_skill_log` entries for this char def, and checks GameEnd.
pub fn defeat_character_v2(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    who: u8,
    slot: usize,
) -> bool {
    let p = &mut state.players[who as usize];
    let ch = &mut p.characters[slot];
    if !ch.alive {
        return false;
    }
    let ch_def = ch.def_idx;
    let cdef = &reg.characters[ch_def as usize];
    ch.alive = false;
    ch.hp = 0;
    ch.energy = 0;
    ch.aura = AuraKind::None;
    // Reset specialEnergy if character has one
    if cdef.special_energy_var != u8::MAX
        && let Some(vc_slot) = find_var_slot(cdef.var_configs, cdef.special_energy_var)
    {
        let extra_idx = cdef.var_configs[..vc_slot]
            .iter()
            .filter(|c| !is_core_char_var_id(c.var_id))
            .count();
        if let Some(cell) = ch.extra_vars.get_mut(extra_idx) {
            *cell = 0;
        }
    }
    p.has_defeated = true;
    if state.phase == crate::v2::types::PhaseKind::Action {
        state.opp_pub.action_caused_ko = true;
    }
    // Remove roundSkillLog entries for defeated character
    let mut i = 0;
    while i < p.round_skill_log.len() {
        if p.round_skill_log.as_slice()[i].char_def_idx == ch_def {
            p.round_skill_log.remove(i);
        } else {
            i += 1;
        }
    }
    p.listen_dirty = true;
    true
}

/// Check game end condition (`failedPlayers` in upstream `event_batch.ts`).
pub fn check_game_end_v2(state: &mut GameStateV2) -> bool {
    let a0 = state.players[0].alive_count();
    let a1 = state.players[1].alive_count();
    if a0 == 0 || a1 == 0 {
        if state.phase != PhaseKind::GameEnd {
            state.prev_phase = Some(state.phase);
            state.phase = PhaseKind::GameEnd;
        }
        state.waiting = WaitingV2::GameOver;
        state.winner = if a0 > 0 {
            0
        } else if a1 > 0 {
            1
        } else {
            255 // exact draw matching upstream `failedPlayers.size === 2 -> winner = null`
        };
        return true;
    }
    false
}

/// Strip all attachments hosted by `card_uid` (upstream `parentMoved` on `moveEntity`).
pub fn strip_card_attachments(state: &mut GameStateV2, who: u8, card_uid: Uid) {
    let p = &mut state.players[who as usize];
    let mut i = 0;
    while i < p.attachments.len() {
        if p.attachments.as_slice()[i].host_uid == card_uid {
            p.attachments.remove(i);
            p.listen_dirty = true;
        } else {
            i += 1;
        }
    }
}

/// Remove an entity from its live zone and push it onto `removed_entities` (for same-turn `onDispose` / `onEntrySettled`).
pub fn remove_entity_to_graveyard(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    uid: Uid,
) -> Option<(EntityArea, DefIdx, u8)> {
    for who in 0..2u8 {
        let p = &mut state.players[who as usize];
        for ch in &mut p.characters {
            if let Some(pos) = ch.entities.iter().position(|e| e.uid == uid) {
                let ent = ch.entities.remove(pos);
                let mut vars = [0i32; 6];
                vars[..3].copy_from_slice(&ent.vars);
                let area = EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: ch.uid,
                };
                if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                    p.removed_entities.push(RemovedInst {
                        uid: ent.uid,
                        def_idx: ent.def_idx,
                        entry_status: EntryStatusKind::Settled,
                        not_initial: false,
                        snapshot_dice_cost: 0,
                        vars,
                    });
                }
                p.listen_dirty = true;
                return Some((area, ent.def_idx, 0));
            }
        }
        if let Some(pos) = p.combat_statuses.iter().position(|e| e.uid == uid) {
            let ent = p.combat_statuses.remove(pos);
            let area = EntityArea {
                who,
                kind: AreaKind::CombatStatuses,
                host_uid: Uid::NONE,
            };
            if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                p.removed_entities.push(RemovedInst {
                    uid: ent.uid,
                    def_idx: ent.def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    snapshot_dice_cost: 0,
                    vars: ent.vars,
                });
            }
            p.listen_dirty = true;
            return Some((area, ent.def_idx, 0));
        }
        if let Some(pos) = p.summons.iter().position(|e| e.uid == uid) {
            let ent = p.summons.remove(pos);
            let mut vars = [0i32; 6];
            vars[..4].copy_from_slice(&ent.vars);
            let area = EntityArea {
                who,
                kind: AreaKind::Summons,
                host_uid: Uid::NONE,
            };
            if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                p.removed_entities.push(RemovedInst {
                    uid: ent.uid,
                    def_idx: ent.def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    snapshot_dice_cost: 0,
                    vars,
                });
            }
            p.listen_dirty = true;
            return Some((area, ent.def_idx, 0));
        }
        if let Some(pos) = p.supports.iter().position(|e| e.uid == uid) {
            let ent = p.supports.remove(pos);
            let mut vars = [0i32; 6];
            vars[..4].copy_from_slice(&ent.vars);
            let area = EntityArea {
                who,
                kind: AreaKind::Supports,
                host_uid: Uid::NONE,
            };
            if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                p.removed_entities.push(RemovedInst {
                    uid: ent.uid,
                    def_idx: ent.def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    snapshot_dice_cost: 0,
                    vars,
                });
            }
            p.listen_dirty = true;
            return Some((area, ent.def_idx, 0));
        }
        if let Some(pos) = p.hands.iter().position(|e| e.uid == uid) {
            let def_idx = p.hands.as_slice()[pos].def_idx;
            let snap_cost = effective_card_cost(reg, state, who, uid, def_idx)
                .0
                .dice_total();
            let p = &mut state.players[who as usize];
            let ent = p.hands.remove(pos);
            let new_len = p.hands.len();
            let mut vars = [0i32; 6];
            vars[..4].copy_from_slice(&ent.vars);
            let area = EntityArea {
                who,
                kind: AreaKind::Hands,
                host_uid: Uid::NONE,
            };
            if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                p.removed_entities.push(RemovedInst {
                    uid: ent.uid,
                    def_idx: ent.def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: ent.not_initial,
                    snapshot_dice_cost: snap_cost,
                    vars,
                });
            }
            p.listen_dirty = true;
            state.opp_pub.on_hand_remove(who, pos, new_len);
            return Some((area, ent.def_idx, snap_cost));
        }
        if let Some(pos) = p.pile.iter().position(|e| e.uid == uid) {
            let def_idx = p.pile.as_slice()[pos].def_idx;
            let snap_cost = effective_card_cost(reg, state, who, uid, def_idx)
                .0
                .dice_total();
            let p = &mut state.players[who as usize];
            let ent = p.pile.remove(pos);
            let mut vars = [0i32; 6];
            vars[..4].copy_from_slice(&ent.vars);
            let area = EntityArea {
                who,
                kind: AreaKind::Pile,
                host_uid: Uid::NONE,
            };
            if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                p.removed_entities.push(RemovedInst {
                    uid: ent.uid,
                    def_idx: ent.def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: ent.not_initial,
                    snapshot_dice_cost: snap_cost,
                    vars,
                });
            }
            p.listen_dirty = true;
            return Some((area, ent.def_idx, snap_cost));
        }
        if let Some(pos) = p.attachments.iter().position(|e| e.uid == uid) {
            let ent = p.attachments.remove(pos);
            let mut vars = [0i32; 6];
            vars[0] = ent.layer;
            let host_kind = if p.hands.iter().any(|c| c.uid == ent.host_uid) {
                AreaKind::Hands
            } else if p.pile.iter().any(|c| c.uid == ent.host_uid) {
                AreaKind::Pile
            } else {
                AreaKind::RemovedEntities
            };
            let area = EntityArea {
                who,
                kind: host_kind,
                host_uid: ent.host_uid,
            };
            if p.removed_entities.len() < MAX_REMOVED_PER_PLAYER {
                p.removed_entities.push(RemovedInst {
                    uid: ent.uid,
                    def_idx: ent.def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    snapshot_dice_cost: 0,
                    vars,
                });
            }
            p.listen_dirty = true;
            return Some((area, ent.def_idx, 0));
        }
    }
    None
}
