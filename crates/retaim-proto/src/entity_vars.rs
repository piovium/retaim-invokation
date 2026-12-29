// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Unified entity and character variable reconciliation combining:
// 1) Initial `var_configs` defaults (or tracked `ModifyEntityVarEM`/`ResetVariablesEM` values),
// 2) Authoritative `pb::EntityState` / `pb::CharacterState` visible fields,
// 3) `has_usage_per_round == false` and `hint_icon` invariants, and
// 4) `description_dictionary` reverse token extractors (`[GCG_TOKEN_*]`).

use retaim_core::v2::defs::{CharDefV2, EntityDefV2, RegistryV2};
use retaim_core::v2::generated::meta::{VAR_USAGEPERROUND, VAR_USAGEPERROUND1, VAR_USAGEPERROUND2};
use retaim_core::v2::primitives::{compute_inserted_vars, is_core_char_var_id};
use retaim_core::v2::types::DefIdx;

use crate::pb;

/// `cards/support/adventure.gts`: the wire exposes progress, not the one-shot
/// stage counters. Only project these after the adventure chain has resolved.
pub(crate) fn reconcile_adventure_stages(
    def: &EntityDefV2,
    support: &pb::EntityState,
    tracked: &[(u8, i32)],
    vars: &mut [i32; 4],
) {
    reconcile_adventure_stages_capped(def, support, tracked, vars, None);
}

/// Capped variant of [`reconcile_adventure_stages`] used during mid-action `SelectCard` /
/// `SelectOption` prompts so stages settled prior to the current action match replayed state
/// without prematurely clearing a stage triggered mid-chain.
pub(crate) fn reconcile_adventure_stages_capped(
    def: &EntityDefV2,
    support: &pb::EntityState,
    tracked: &[(u8, i32)],
    vars: &mut [i32; 4],
    max_exp: Option<i32>,
) {
    let reg = &retaim_core::REGISTRY_V2;
    let thresholds: &[(&str, i32)] = match def.official_id {
        321032 => &[("stage1", 2), ("stage2", 4), ("stage3", 8)],
        321033 => &[("stage5", 5), ("stage12", 12)],
        321034 => &[("stage1", 2), ("stage2", 4), ("stage3", 6)],
        321040 => &[("stage3", 10)],
        _ => return,
    };
    let Some(exp) = support.variable_value else {
        return;
    };
    let eff_exp = match max_exp {
        Some(cap) => exp.min(cap),
        None => exp,
    };
    if Some(def.visible_var) != reg.find_var_id("exp")
        || support.variable_name.as_deref() != Some("exp")
    {
        return;
    }
    for (vc, value) in def.var_configs.iter().zip(vars) {
        if thresholds
            .iter()
            .any(|&(name, n)| eff_exp >= n && Some(vc.var_id) == reg.find_var_id(name))
            && !tracked.iter().any(|&(id, _)| id == vc.var_id)
        {
            *value = 0;
        }
    }
}

/// Reconcile a character's non-core `CharInst::extra_vars` (up to 4 slots) from tracked
/// `EntityLedger` mutations + authoritative `pb::CharacterState.special_energy_name`/`energy`.
pub fn reconcile_char_extra_vars(
    reg: &RegistryV2,
    cdef: &CharDefV2,
    pb_ch: &pb::CharacterState,
    tracked_vars: &[(u8, i32)],
) -> [i32; 4] {
    let mut extra_vars = [0i32; 4];
    let mut extra_idx = 0usize;
    for vc in cdef.var_configs {
        if !is_core_char_var_id(vc.var_id) && extra_idx < extra_vars.len() {
            let v = tracked_vars
                .iter()
                .find(|&&(vid, _)| vid == vc.var_id)
                .map_or(vc.initial, |&(_, val)| val);
            extra_vars[extra_idx] = v.clamp(vc.lower, vc.upper);
            extra_idx += 1;
        }
    }
    if let Some(ref sname) = pb_ch.special_energy_name
        && let Some(vid) = reg.find_var_id(sname)
        && let Some(slot) = cdef.var_configs.iter().position(|vc| vc.var_id == vid)
    {
        let se_idx = cdef.var_configs[..slot]
            .iter()
            .filter(|vc| !is_core_char_var_id(vc.var_id))
            .count();
        if se_idx < extra_vars.len() {
            extra_vars[se_idx] = pb_ch.energy;
        }
    }
    extra_vars
}

/// Reconcile an entity's variables (up to `K` slots) from initial defaults, tracked ledger vars,
/// authoritative `pb::EntityState`, `has_usage_per_round`, `hint_icon`, and `description_dictionary`.
pub fn reconcile_entity_vars<const K: usize>(
    reg: &RegistryV2,
    def_idx: DefIdx,
    ent: &pb::EntityState,
    tracked_vars: &[(u8, i32)],
) -> [i32; K] {
    let ed = &reg.entities[def_idx as usize];
    let mut vars = compute_inserted_vars::<K>(ed.var_configs, None, &[], false);

    // 1. Apply persisted tracked vars (from ModifyEntityVarEM / ResetVariablesEM)
    for &(vid, val) in tracked_vars {
        if let Some(slot) = ed.var_configs.iter().position(|vc| vc.var_id == vid)
            && slot < K
        {
            let vc = &ed.var_configs[slot];
            vars[slot] = val.clamp(vc.lower, vc.upper);
        }
    }

    // 2. Apply authoritative visible variable_name/variable_value
    let mut explicitly_set_slot = None;
    if let Some(val) = ent.variable_value {
        let target_slot = ent
            .variable_name
            .as_deref()
            .and_then(|name| reg.find_var_id(name))
            .and_then(|vid| ed.var_configs.iter().position(|vc| vc.var_id == vid))
            .or_else(|| {
                if ed.visible_var != u8::MAX {
                    ed.var_configs
                        .iter()
                        .position(|vc| vc.var_id == ed.visible_var)
                } else {
                    Some(0)
                }
            });
        if let Some(s) = target_slot
            && s < K
        {
            vars[s] = val;
            explicitly_set_slot = Some(s);
        }
    }

    // 3. Authoritative `has_usage_per_round == false` zeroes all `usagePerRound*` vars;
    // when `has_usage_per_round == true` on a single-`usagePerRound*` entity, self-heal
    // any stale `<= 0` tracked value back to `initial.max(1)`.
    if !ent.has_usage_per_round {
        for (uslot, vc) in ed.var_configs.iter().enumerate() {
            if uslot < K
                && explicitly_set_slot != Some(uslot)
                && (vc.var_id == VAR_USAGEPERROUND
                    || vc.var_id == VAR_USAGEPERROUND1
                    || vc.var_id == VAR_USAGEPERROUND2)
            {
                vars[uslot] = 0;
            }
        }
    } else {
        let mut usage_count = 0usize;
        let mut single_slot = None;
        for (uslot, vc) in ed.var_configs.iter().enumerate() {
            if uslot < K
                && (vc.var_id == VAR_USAGEPERROUND
                    || vc.var_id == VAR_USAGEPERROUND1
                    || vc.var_id == VAR_USAGEPERROUND2)
            {
                usage_count += 1;
                single_slot = Some(uslot);
            }
        }
        if usage_count == 1
            && let Some(uslot) = single_slot
            && explicitly_set_slot != Some(uslot)
            && vars[uslot] <= 0
        {
            let vc = &ed.var_configs[uslot];
            vars[uslot] = vc.initial.max(1).clamp(vc.lower, vc.upper);
        }
    }

    // 4. Authoritative `hint_icon`
    if let Some(hi) = ent.hint_icon
        && let Some(hvid) = reg.find_var_id("hintIcon")
        && let Some(hslot) = ed.var_configs.iter().position(|vc| vc.var_id == hvid)
        && hslot < K
        && explicitly_set_slot != Some(hslot)
    {
        let vc = &ed.var_configs[hslot];
        vars[hslot] = hi.clamp(vc.lower, vc.upper);
    }
    if let Some(hi) = ent.hint_icon
        && (1..=4).contains(&hi)
    {
        for vname in ["swirledUsage", "chpeDamagedUsage"] {
            if let Some(vid) = reg.find_var_id(vname)
                && let Some(slot) = ed.var_configs.iter().position(|vc| vc.var_id == vid)
                && slot < K
                && explicitly_set_slot != Some(slot)
            {
                vars[slot] = 0;
            }
        }
    }

    // 5. Reverse-extract embedded numeric counters from `description_dictionary`
    if let Some(ht) = ent.description_dictionary.get("[GCG_TOKEN_HINT_TEXT]")
        && let Ok(val) = ht.trim().parse::<i32>()
    {
        for vname in ["effect", "ferocity", "damageValue", "atk"] {
            if let Some(vid) = reg.find_var_id(vname)
                && let Some(slot) = ed.var_configs.iter().position(|vc| vc.var_id == vid)
                && slot < K
                && explicitly_set_slot != Some(slot)
            {
                let vc = &ed.var_configs[slot];
                vars[slot] = val.clamp(vc.lower, vc.upper);
                break;
            }
        }
    }
    for (dict_key, candidates) in [
        (
            "[GCG_TOKEN_COUNTER]",
            &[
                "supports",
                "damageValue",
                "playedCard",
                "drawnCard",
                "count",
            ][..],
        ),
        ("[GCG_TOKEN_COUNTER_2]", &["summons"][..]),
        (
            "[GCG_TOKEN_SHIELD]",
            &["extraMaxHealth", "healedPts", "shield"][..],
        ),
    ] {
        if let Some(raw) = ent.description_dictionary.get(dict_key)
            && let Ok(val) = raw.trim().parse::<i32>()
        {
            for vname in candidates {
                if let Some(vid) = reg.find_var_id(vname)
                    && let Some(slot) = ed.var_configs.iter().position(|vc| vc.var_id == vid)
                    && slot < K
                    && explicitly_set_slot != Some(slot)
                {
                    let vc = &ed.var_configs[slot];
                    vars[slot] = val.clamp(vc.lower, vc.upper);
                    break;
                }
            }
        }
    }

    vars
}
