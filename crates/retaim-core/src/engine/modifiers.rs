// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Card, switch, and skill cost modifiers with fast-path inlining and cold slow paths.

use super::*;

#[inline(always)]
pub(super) fn compute_card_cost_for_target(
    reg: &Registry,
    p: &PlayerState,
    hc: HandCard,
    target_slot: u8,
) -> DiceCost {
    let mut cost = reg.cards[hc.def_idx as usize].cost;
    if hc.cost_delta < 0 {
        cost = cost.reduce((-hc.cost_delta) as u8, false);
    } else if hc.cost_delta > 0 {
        cost.void = cost.void.saturating_add(hc.cost_delta as u8);
    }
    if (p.listen_mask & event_mask::HAS_CARD_COST_MOD) == 0 {
        return cost;
    }
    compute_card_cost_for_target_slow(reg, p, hc, target_slot, cost)
}

#[cold]
#[inline(never)]
fn compute_card_cost_for_target_slow(
    reg: &Registry,
    p: &PlayerState,
    hc: HandCard,
    target_slot: u8,
    mut cost: DiceCost,
) -> DiceCost {
    let cdef = &reg.cards[hc.def_idx as usize];
    let is_talent_card = (cdef.talent_char_id != 0 && cdef.official_id != 117121)
        || cdef.official_id == CARD_LIGHTNING_STILETTO;
    // Artifact talent cost reduction (e.g. Thundering Fury / Witch's Scorching Hat / Golden Troupe on Talent cards)
    if is_talent_card && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
        let ch = &p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            if (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
                && matches!(
                    reg.cards[ch.artifact_idx as usize].official_id,
                    312025 | 312026
                )
                && ch.artifact_match_used > 0
            {
                let deduct = ch.artifact_match_used.min(cost.total_dice());
                cost = cost.reduce(deduct, false);
            }
            if (p.listen_mask & event_mask::MODIFY_ACTION_COST) != 0 {
                for tr in reg.cards[ch.artifact_idx as usize].ongoing_triggers {
                    if let TriggerKind::ModifyCardOrSkillCost {
                        for_talent: true,
                        elem_filter,
                        cost_reduction,
                        per_round_limit,
                        ..
                    } = *tr
                        && (per_round_limit == 0 || ch.artifact_round_used < per_round_limit)
                        && (elem_filter == DiceType::Unspecified || cost.elem_type == elem_filter)
                        && cost.elem_count > 0
                    {
                        cost = cost.reduce(cost_reduction, false);
                        break;
                    }
                }
            }
        }
    }
    // Ancient Courtyard (In Effect, 300001): next weapon or artifact costs 2 less Omni
    if (p.special_flags & special_flag::HAS_ANCIENT_COURTYARD) != 0
        && cdef.kind == CardKind::Equipment
        && matches!(
            cdef.equipment_slot,
            EquipmentSlot::Weapon | EquipmentSlot::Artifact
        )
    {
        cost = cost.reduce(2, false);
    }
    // LyresongInEffect2 (303224, -2 Omni) / LyresongInEffect1 (303232, -1 Omni) on next artifact
    if cdef.kind == CardKind::Equipment && cdef.equipment_slot == EquipmentSlot::Artifact {
        for st in p.combat_statuses.iter() {
            match reg.statuses[st.def_idx as usize].official_id {
                303224 => cost = cost.reduce(2, false),
                303232 => cost = cost.reduce(1, false),
                _ => {}
            }
        }
    }
    // Dunyarzad (322016): -1 Omni on ally support card (1/round)
    if (p.special_flags & special_flag::HAS_MAMERE) != 0
        && cdef.kind == CardKind::Support
        && cdef.official_id / 1000 == 322
        && p.supports
            .iter()
            .any(|sp| reg.cards[sp.def_idx as usize].official_id == 322016 && sp.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // Seed Dispensary (323005): -1 Omni on support card with current cost >= 2 (1/round, 2 usages)
    if cdef.kind == CardKind::Support {
        for sp in p.supports.iter() {
            if reg.cards[sp.def_idx as usize].official_id == 323005
                && sp.round_used == 0
                && sp.usage > 0
                && cost.total_dice() >= 2
            {
                cost = cost.reduce(1, false);
            }
        }
    }
    // Sumeru City (321010): -1 Omni on talent card if dice <= hands (1/round per support)
    if is_talent_card && (p.dice.total() as usize) <= p.hands.len() {
        for sp in p.supports.iter() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                cost = cost.reduce(1, false);
            }
        }
    }
    // Stormterror's Lair (321015): -1 Omni on talent card (1/round)
    if is_talent_card
        && p.supports
            .iter()
            .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // ConductorsTopHatInEffect (301204) & KingsSquireStatus (301103) on target char: discount on talent card
    if is_talent_card && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
        for st in p.characters[(target_slot - 1) as usize].statuses.iter() {
            match reg.statuses[st.def_idx as usize].official_id {
                301204 => cost = cost.reduce(1, false),
                301103 => cost = cost.reduce(2, false),
                _ => {}
            }
        }
    }
    // Starcaller's Watch (311112): each alive holder reduces non-initial-pile card cost by 1 Omni (1/round)
    if (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token {
        for ch in &p.characters {
            if ch.is_alive()
                && ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311112
                && ch.weapon_round_used == 0
            {
                cost = cost.reduce(1, false);
            }
        }
    }
    // OasisNourishment (127026): -1 Omni for AwakenMyKindred (127021)
    if cdef.official_id == 127021
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 127026)
    {
        cost = cost.reduce(1, false);
    }
    // ArtOfSleepyMeditationInEffect (303239): next card not in initial pile costs -2 Omni
    if ((hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token)
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 303239)
    {
        cost = cost.reduce(2, false);
    }
    cost
}

#[inline(always)]
pub(super) fn consume_card_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    hc: HandCard,
    cdef: &crate::card_def::CardDef,
    target_slot: u8,
    pre_dice_total: u8,
) {
    if (p.listen_mask & event_mask::HAS_CARD_COST_MOD) == 0 {
        return;
    }
    consume_card_cost_modifiers_slow(reg, p, hc, cdef, target_slot, pre_dice_total);
}

#[cold]
#[inline(never)]
fn consume_card_cost_modifiers_slow(
    reg: &Registry,
    p: &mut PlayerState,
    hc: HandCard,
    cdef: &crate::card_def::CardDef,
    target_slot: u8,
    pre_dice_total: u8,
) {
    // ArtOfSleepyMeditationInEffect (303239): consume once when playing a non-initial-pile card
    if ((hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token)
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303239)
    {
        p.combat_statuses.remove(pos);
        recompute_listen_mask(reg, p);
    }
    // OasisNourishment (127026): consume 1 usage when playing AwakenMyKindred (127021)
    if cdef.official_id == 127021
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 127026)
    {
        let mut rem = false;
        if let Some(st_mut) = p.combat_statuses.get_mut(pos) {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            p.combat_statuses.remove(pos);
            recompute_listen_mask(reg, p);
        }
    }
    let is_talent_card = (cdef.talent_char_id != 0 && cdef.official_id != 117121)
        || cdef.official_id == CARD_LIGHTNING_STILETTO;
    // Starcaller's Watch (311112): each alive holder consumes 1/round on non-initial-pile card & gains StarcallersWatchInEffect (301113, max 2)
    if (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token {
        for c in 0..MAX_CHARS {
            let trigger_sw = {
                let ch = &mut p.characters[c];
                if ch.is_alive()
                    && ch.weapon_idx != INVALID_DEF
                    && reg.cards[ch.weapon_idx as usize].official_id == 311112
                    && ch.weapon_round_used == 0
                {
                    ch.weapon_round_used += 1;
                    true
                } else {
                    false
                }
            };
            if trigger_sw && let Some(sw_idx) = reg.find_status_idx(301113) {
                add_char_status(reg, p, c, sw_idx);
                for st in p.characters[c].statuses.iter_mut() {
                    if st.def_idx == sw_idx && st.usage > 2 {
                        st.usage = 2;
                    }
                }
                p.listen_mask |= event_mask::ON_INCREASE_DAMAGE;
            }
        }
    }
    // Dunyarzad (322016): consume per-round ally discount
    let mut support_cost_before_seed = cdef.cost;
    if hc.cost_delta < 0 {
        support_cost_before_seed = support_cost_before_seed.reduce((-hc.cost_delta) as u8, false);
    } else if hc.cost_delta > 0 {
        support_cost_before_seed.void = support_cost_before_seed
            .void
            .saturating_add(hc.cost_delta as u8);
    }
    if (p.special_flags & special_flag::HAS_MAMERE) != 0
        && cdef.kind == CardKind::Support
        && cdef.official_id / 1000 == 322
        && support_cost_before_seed.total_dice() > 0
        && let Some(pos) = p.supports.iter().position(|sp| {
            reg.cards[sp.def_idx as usize].official_id == 322016 && sp.round_used == 0
        })
    {
        p.supports.get_mut(pos).unwrap().round_used += 1;
        support_cost_before_seed = support_cost_before_seed.reduce(1, false);
    }
    // Seed Dispensary (323005): consume 1/round + 1 usage on support card with current cost >= 2
    if cdef.kind == CardKind::Support {
        let mut si = 0usize;
        let mut seed_removed = false;
        while si < p.supports.len() {
            let sp = p.supports.as_slice()[si];
            if reg.cards[sp.def_idx as usize].official_id == 323005
                && sp.round_used == 0
                && sp.usage > 0
                && support_cost_before_seed.total_dice() >= 2
            {
                support_cost_before_seed = support_cost_before_seed.reduce(1, false);
                let mut rem = false;
                if let Some(sp_mut) = p.supports.get_mut(si) {
                    sp_mut.round_used += 1;
                    if sp_mut.usage != INFINITE_USAGE {
                        sp_mut.usage = sp_mut.usage.saturating_sub(1);
                        if sp_mut.usage == 0 {
                            rem = true;
                        }
                    }
                }
                if rem {
                    p.supports.remove(si);
                    seed_removed = true;
                    continue;
                }
            }
            si += 1;
        }
        if seed_removed {
            recompute_listen_mask(reg, p);
        }
    }
    // Sumeru City (321010): consume 1/round per support on talent card if pre-payment dice <= hands
    if is_talent_card && (pre_dice_total as usize) <= p.hands.len() {
        for sp in p.supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                sp.round_used = 1;
            }
        }
    }
    // Stormterror's Lair (321015): consume per-round + usage on talent card
    if is_talent_card
        && let Some(pos) = p.supports.iter().position(|sp| {
            reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0
        })
    {
        let mut rem = false;
        if let Some(sp_mut) = p.supports.get_mut(pos) {
            sp_mut.round_used += 1;
            if sp_mut.usage != 255 {
                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                if sp_mut.usage == 0 {
                    rem = true;
                }
            }
        }
        if rem {
            p.supports.remove(pos);
            recompute_listen_mask(reg, p);
        }
    }
    // ConductorsTopHatInEffect (301204) & KingsSquireStatus (301103) on target char: consume on talent card
    if is_talent_card && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
        let mut rem_any = false;
        let ch = &mut p.characters[(target_slot - 1) as usize];
        let mut si = 0usize;
        while si < ch.statuses.len() {
            if matches!(
                reg.statuses[ch.statuses.as_slice()[si].def_idx as usize].official_id,
                301204 | 301103
            ) {
                ch.statuses.remove(si);
                rem_any = true;
            } else {
                si += 1;
            }
        }
        if rem_any {
            recompute_listen_mask(reg, p);
        }
    }
    // Golden Troupe (312025/312026) reward consumption on Talent card
    if (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
        && is_talent_card
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &mut p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF
            && matches!(
                reg.cards[ch.artifact_idx as usize].official_id,
                312025 | 312026
            )
            && ch.artifact_match_used > 0
        {
            let deduct = ch.artifact_match_used.min(cdef.cost.total_dice());
            ch.artifact_match_used -= deduct;
        }
    }
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return;
    }
    if (p.special_flags & special_flag::HAS_ANCIENT_COURTYARD) != 0
        && cdef.kind == CardKind::Equipment
        && matches!(
            cdef.equipment_slot,
            EquipmentSlot::Weapon | EquipmentSlot::Artifact
        )
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 300001)
    {
        p.combat_statuses.remove(pos);
        recompute_listen_mask(reg, p);
    }
    if cdef.kind == CardKind::Equipment && cdef.equipment_slot == EquipmentSlot::Artifact {
        let mut ci = 0;
        while ci < p.combat_statuses.len() {
            let sid = reg.statuses[p.combat_statuses.as_slice()[ci].def_idx as usize].official_id;
            if matches!(sid, 303224 | 303232) {
                p.combat_statuses.remove(ci);
                recompute_listen_mask(reg, p);
            } else {
                ci += 1;
            }
        }
    }
    if is_talent_card && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
        let ch = &mut p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            for tr in reg.cards[ch.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_talent: true,
                    elem_filter,
                    per_round_limit,
                    ..
                } = *tr
                    && (per_round_limit == 0 || ch.artifact_round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified || cdef.cost.elem_type == elem_filter)
                    && cdef.cost.elem_count > 0
                {
                    ch.artifact_round_used += 1;
                    break;
                }
            }
        }
    }
}

#[inline(always)]
pub(super) fn compute_switch_modifiers(
    reg: &Registry,
    p: &PlayerState,
    opp: &PlayerState,
    target_idx: Option<u8>,
) -> (DiceCost, bool) {
    if (p.listen_mask & event_mask::HAS_SWITCH_MOD) == 0
        && (opp.listen_mask & event_mask::HAS_OPP_SWITCH_MOD) == 0
    {
        return (DiceCost::ONE_VOID, false);
    }
    compute_switch_modifiers_slow(reg, p, opp, target_idx)
}

#[cold]
#[inline(never)]
fn compute_switch_modifiers_slow(
    reg: &Registry,
    p: &PlayerState,
    opp: &PlayerState,
    target_idx: Option<u8>,
) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;

    // Mirror Maiden Refraction (122021/122022): +1 Void switch cost when switching away from afflicted active
    if p.active().statuses.iter().any(|st| {
        matches!(
            reg.statuses[st.def_idx as usize].official_id,
            122021 | 122022
        )
    }) {
        cost.void = cost.void.saturating_add(1);
    }
    // Electro Hypostasis ChainsOfWardingThunder (124013): +1 Void switch cost (1/round) while opp has summon
    if opp
        .summons
        .iter()
        .any(|sm| reg.summons[sm.def_idx as usize].official_id == 124013 && sm.round_used == 0)
    {
        cost.void = cost.void.saturating_add(1);
    }
    // Wanderer Descent (115062): while active, -1 Omni switch cost (deals 1 Anemo on switch)
    if p.active()
        .statuses
        .iter()
        .any(|st| reg.statuses[st.def_idx as usize].official_id == 115062)
    {
        cost = cost.reduce(1, false);
    }
    // Xiao YakshasMask (115041): -1 Omni switch cost while active (1/round)
    if p.active()
        .statuses
        .iter()
        .any(|st| reg.statuses[st.def_idx as usize].official_id == 115041 && st.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // Barbara GloriousSeason (212011): while MelodyLoop (112011) is on field, -1 Omni switch cost (1/round)
    if p.summons
        .iter()
        .any(|sm| reg.summons[sm.def_idx as usize].official_id == 112011)
        && p.characters.iter().any(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 212011
                && ch.talent_round_used == 0
        })
    {
        cost = cost.reduce(1, false);
    }
    // Kirara CountlessSightsToSee (217071): -1 Omni switch cost while Kirara is active (1/round)
    if p.active().talent_idx != INVALID_DEF
        && reg.cards[p.active().talent_idx as usize].official_id == 217071
        && p.active().talent_round_used == 0
    {
        cost = cost.reduce(1, false);
    }
    // Kamisato Ayaka KantenSenmyouBlessing (211051): -1 Omni when switching to Ayaka (1/round)
    if let Some(ti) = target_idx
        && (ti as usize) < MAX_CHARS
        && p.characters[ti as usize].talent_idx != INVALID_DEF
        && reg.cards[p.characters[ti as usize].talent_idx as usize].official_id == 211051
        && p.characters[ti as usize].talent_round_used == 0
    {
        cost = cost.reduce(1, false);
    }
    // Kazuha MidareRanzan (115051/115053..115056): fast switch when switching INTO holder (usage > 0)
    if let Some(ti) = target_idx
        && (ti as usize) < MAX_CHARS
        && p.characters[ti as usize].statuses.iter().any(|st| {
            matches!(
                reg.statuses[st.def_idx as usize].official_id,
                115051 | 115053..=115056
            ) && st.usage > 0
        })
    {
        fast = true;
    }

    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    let active_def = &reg.characters[p.active().def_idx as usize];
    if active_def.official_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
    }

    for st in p.combat_statuses.iter() {
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                if cost_reduction > 0 {
                    cost = cost.reduce(cost_reduction, false);
                }
                if make_fast {
                    fast = true;
                }
            }
        }
    }

    for sp in p.supports.iter() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                if cost_reduction > 0 {
                    cost = cost.reduce(cost_reduction, false);
                }
                if make_fast {
                    fast = true;
                }
            }
        }
    }

    if (p.special_flags & special_flag::HAS_SOLAR_ISOTOMA) != 0 {
        for sm in p.summons.iter() {
            if reg.summons[sm.def_idx as usize].official_id == 116041 && sm.round_used == 0 {
                fast = true;
            }
        }
    }

    (cost, fast)
}

#[inline(always)]
pub(super) fn consume_switch_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    opp: &mut PlayerState,
    target_idx: u8,
) -> (DiceCost, bool) {
    if (p.listen_mask & event_mask::HAS_SWITCH_MOD) == 0
        && (opp.listen_mask & event_mask::HAS_OPP_SWITCH_MOD) == 0
    {
        return (DiceCost::ONE_VOID, false);
    }
    consume_switch_modifiers_slow(reg, p, opp, target_idx)
}

#[cold]
#[inline(never)]
fn consume_switch_modifiers_slow(
    reg: &Registry,
    p: &mut PlayerState,
    opp: &mut PlayerState,
    target_idx: u8,
) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;

    // Mirror Maiden Refraction (122021/122022): +1 Void switch cost when switching away from afflicted active
    if p.active().statuses.iter().any(|st| {
        matches!(
            reg.statuses[st.def_idx as usize].official_id,
            122021 | 122022
        )
    }) {
        cost.void = cost.void.saturating_add(1);
    }
    // Electro Hypostasis ChainsOfWardingThunder (124013): +1 Void switch cost (1/round) while opp has summon
    for sm in opp.summons.iter_mut() {
        if reg.summons[sm.def_idx as usize].official_id == 124013 && sm.round_used == 0 {
            sm.round_used = 1;
            cost.void = cost.void.saturating_add(1);
            break;
        }
    }
    // Wanderer Descent (115062): while active, -1 Omni switch cost & flag counter = 1 for switchActive 1 Anemo
    {
        let act_i = p.active_idx as usize;
        for st in p.characters[act_i].statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 115062 {
                st.counter = 1;
                cost = cost.reduce(1, false);
                break;
            }
        }
    }
    // Xiao YakshasMask (115041): -1 Omni switch cost while active (1/round)
    {
        let act_i = p.active_idx as usize;
        for st in p.characters[act_i].statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 115041 && st.round_used == 0 {
                st.round_used = 1;
                cost = cost.reduce(1, false);
                break;
            }
        }
    }
    // Barbara GloriousSeason (212011): while MelodyLoop (112011) is on field, -1 Omni switch cost (1/round)
    if cost.total_dice() > 0
        && p.summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 112011)
        && let Some(bc) = p.characters.iter().position(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 212011
                && ch.talent_round_used == 0
        })
    {
        p.characters[bc].talent_round_used = 1;
        cost = cost.reduce(1, false);
    }
    // Kirara CountlessSightsToSee (217071): -1 Omni switch cost while Kirara is active (1/round)
    if p.active().talent_idx != INVALID_DEF
        && reg.cards[p.active().talent_idx as usize].official_id == 217071
        && p.active().talent_round_used == 0
        && cost.total_dice() > 0
    {
        p.active_mut().talent_round_used += 1;
        cost = cost.reduce(1, false);
    }
    // Kamisato Ayaka KantenSenmyouBlessing (211051): -1 Omni when switching to Ayaka (1/round)
    if (target_idx as usize) < MAX_CHARS
        && p.characters[target_idx as usize].talent_idx != INVALID_DEF
        && reg.cards[p.characters[target_idx as usize].talent_idx as usize].official_id == 211051
        && p.characters[target_idx as usize].talent_round_used == 0
        && cost.total_dice() > 0
    {
        p.characters[target_idx as usize].talent_round_used += 1;
        cost = cost.reduce(1, false);
    }
    // Kazuha MidareRanzan (115051/115053..115056): fast switch when switching INTO holder (usage -= 1, autoDispose false)
    let mut midare_fast = false;
    if (target_idx as usize) < MAX_CHARS {
        for st in p.characters[target_idx as usize].statuses.iter_mut() {
            if matches!(
                reg.statuses[st.def_idx as usize].official_id,
                115051 | 115053..=115056
            ) && st.usage > 0
            {
                st.usage -= 1;
                midare_fast = true;
                break;
            }
        }
    }

    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast || midare_fast);
    }

    let active_def_id = reg.characters[p.active().def_idx as usize].official_id;
    if active_def_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
        p.mona_passive_used = true;
    }

    let mut removed_any = false;
    let mut add_winds_of_harmony = false;
    let mut i = 0;
    while i < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[i];
        let mut remove = false;
        let is_stormzone01 = reg.statuses[st.def_idx as usize].official_id == 115032;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                consume_usage,
            } = *tr
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                let mut triggered = false;
                if cost_reduction > 0 && cost.total_dice() > 0 {
                    cost = cost.reduce(cost_reduction, false);
                    triggered = true;
                }
                if make_fast && (!fast || midare_fast) {
                    fast = true;
                    triggered = true;
                }
                if triggered {
                    if is_stormzone01 {
                        add_winds_of_harmony = true;
                    }
                    let st_mut = p.combat_statuses.get_mut(i).unwrap();
                    st_mut.round_used += 1;
                    if consume_usage {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    break;
                }
            }
        }
        if remove {
            p.combat_statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }
    if add_winds_of_harmony && let Some(wh_idx) = reg.find_status_idx(115033) {
        add_combat_status(reg, p, wh_idx);
    }
    fast |= midare_fast;

    for sp in p.supports.iter_mut() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                let mut triggered = false;
                if cost_reduction > 0 && cost.total_dice() > 0 {
                    cost = cost.reduce(cost_reduction, false);
                    triggered = true;
                }
                if make_fast && !fast {
                    fast = true;
                    triggered = true;
                }
                if triggered {
                    sp.round_used += 1;
                }
            }
        }
    }

    if !fast && (p.special_flags & special_flag::HAS_SOLAR_ISOTOMA) != 0 {
        for sm in p.summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id == 116041 && sm.round_used == 0 {
                fast = true;
                sm.round_used += 1;
                break;
            }
        }
    }

    if removed_any {
        recompute_listen_mask(reg, p);
    }
    (cost, fast)
}

pub(super) const SKILL_COST_FLAGS: u32 = special_flag::HAS_DILUC_TALENT
    | special_flag::HAS_SEVENPHASE_FLASH
    | special_flag::HAS_ALBEDO_TALENT
    | special_flag::HAS_GLADIATOR
    | special_flag::HAS_EXPLOSIVE_SPARK
    | special_flag::HAS_GOLDEN_TROUPE;

/// Compute effective skill cost (1-cycle bitmask fast path inlined; cold modifier scan outlined).
#[inline(always)]
pub(super) fn compute_skill_cost(
    reg: &Registry,
    p: &PlayerState,
    sdef: &crate::card_def::SkillDef,
) -> DiceCost {
    if (p.listen_mask & event_mask::HAS_SKILL_COST_MOD) == 0 {
        return sdef.cost;
    }
    compute_skill_cost_slow(reg, p, sdef)
}

#[cold]
#[inline(never)]
pub(super) fn compute_skill_cost_slow(
    reg: &Registry,
    p: &PlayerState,
    sdef: &crate::card_def::SkillDef,
) -> DiceCost {
    let mut cost = sdef.cost;
    let active = p.active();

    // Linnea MasterAdventurer (216141): CaptureProtocol (16141) costs -2 Void (1/round)
    if sdef.official_id == 16141
        && active.talent_idx != INVALID_DEF
        && reg.cards[active.talent_idx as usize].official_id == 216141
        && active.talent_round_used == 0
    {
        cost = cost.reduce(2, true);
    }

    // Venti WindsweptFeathersInEffect (215033): Normal Attack costs -2 Void (usage 2)
    if sdef.skill_type == SkillType::Normal
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 215033)
    {
        cost = cost.reduce(2, true);
    }

    // Splendor of Tranquil Waters (311508): Normal Attack costs -2 Void when lake >= 12 (1/round)
    if sdef.skill_type == SkillType::Normal
        && active.weapon_idx != INVALID_DEF
        && reg.cards[active.weapon_idx as usize].official_id == 311508
        && (active.weapon_round_used >> 1) >= 12
        && (active.weapon_round_used & 1) == 0
    {
        cost = cost.reduce(2, true);
    }

    // Freminet PersTimer (111121): PressurizedFloe (11122) costs -1 Omni when level >= 2
    if sdef.official_id == 11122
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 111121 && st.counter >= 2)
    {
        cost = cost.reduce(1, false);
    }

    // Arataki Itto SuperlativeSuperstrength (116054): Charged Attack with usage >= 2 costs 1 less Void
    if sdef.skill_type == SkillType::Normal
        && p.dice.total().is_multiple_of(2)
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 116054 && st.usage >= 2)
    {
        cost = cost.reduce(1, true);
    }

    // Fast-path bitmask check skips all 6 special skill-cost hooks in 1 CPU cycle when absent
    if (p.special_flags & SKILL_COST_FLAGS) != 0 {
        // Diluc Flowing Flame (213011): 2nd & 3rd Searing Onslaught per round cost 1 less Pyro
        if (p.special_flags & special_flag::HAS_DILUC_TALENT) != 0
            && sdef.official_id == SKILL_SEARING_ONSLAUGHT
            && active.talent_idx != INVALID_DEF
            && reg.cards[active.talent_idx as usize].official_id == CARD_FLOWING_FLAME
            && matches!(active.elem_skill_used_round, 1 | 2)
            && cost.elem_type == DiceType::Pyro
            && cost.elem_count > 0
        {
            cost = cost.reduce(1, false);
        }

        // Golden Troupe's Reward (312025) / Golden Troupe (312026): Elemental skill deducts stored reward dice
        if (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
            && sdef.skill_type == SkillType::Elemental
            && active.artifact_idx != INVALID_DEF
            && matches!(
                reg.cards[active.artifact_idx as usize].official_id,
                312025 | 312026
            )
            && active.artifact_match_used > 0
        {
            let deduct = active.artifact_match_used.min(cost.total_dice());
            cost = cost.reduce(deduct, false);
        }

        if sdef.skill_type == SkillType::Normal {
            // Skirk SevenphaseFlash (111162): normal attacks deduct min(2, special_energy) void dice
            if (p.special_flags & special_flag::HAS_SEVENPHASE_FLASH) != 0
                && active.special_energy > 0
                && active
                    .statuses
                    .iter()
                    .any(|st| reg.statuses[st.def_idx as usize].official_id == 111162)
            {
                let deduct = active.special_energy.min(2);
                cost = cost.reduce(deduct, true);
            }

            // Albedo Descent of Divinity (216041): plunging attack costs 1 less Void while Solar Isotoma is on field
            if (p.special_flags
                & (special_flag::HAS_ALBEDO_TALENT | special_flag::HAS_SOLAR_ISOTOMA))
                == (special_flag::HAS_ALBEDO_TALENT | special_flag::HAS_SOLAR_ISOTOMA)
                && p.plunging == PlungingStatus::Eligible
            {
                cost = cost.reduce(1, true);
            }

            // Gladiator's Triumphus (312029): normal attack costs 1 less Omni when hands <= 2 (once/round)
            if (p.special_flags & special_flag::HAS_GLADIATOR) != 0
                && p.hands.len() <= 2
                && active.artifact_idx != INVALID_DEF
                && reg.cards[active.artifact_idx as usize].official_id == 312029
                && active.artifact_round_used == 0
            {
                cost = cost.reduce(1, false);
            }
        }
    }

    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return cost;
    }

    let is_charged = sdef.skill_type == SkillType::Normal && p.dice.total().is_multiple_of(2);

    // Weapon skill cost reduction (e.g. Tulaytullah's Remembrance 311107: Charged Attack -1 Void, 2/round)
    if active.weapon_idx != INVALID_DEF {
        for tr in reg.cards[active.weapon_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                elem_filter,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && (!charged_only || is_charged)
                && (per_round_limit == 0 || active.weapon_round_used < per_round_limit)
            {
                if charged_only {
                    cost = cost.reduce(cost_reduction, true);
                    break;
                } else if elem_filter == DiceType::Unspecified {
                    cost = cost.reduce(cost_reduction, false);
                    break;
                } else if (cost.elem_type == elem_filter && cost.elem_count > 0) || cost.void > 0 {
                    cost = cost.reduce_elem(elem_filter, cost_reduction);
                    break;
                }
            }
        }
    }

    // Support skill cost reduction (e.g. Chinju Forest 321012: Charged Attack -1 Void)
    for sp in p.supports.iter() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && charged_only
                && is_charged
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                cost = cost.reduce(cost_reduction, true);
                break;
            }
        }
    }

    // Artifact skill cost reduction (e.g. Witch's Scorching Hat / Thundering Fury, once per round).
    // Official GI-TCG `canDeductCostOfType(E)`: matches `elem_type == E` OR `void > 0`!
    if active.artifact_idx != INVALID_DEF {
        let art_id = reg.cards[active.artifact_idx as usize].official_id;
        let art_skill_ok = match art_id {
            312012 => sdef.skill_type == SkillType::Normal,
            312013 => sdef.skill_type == SkillType::Elemental,
            _ => true,
        };
        if art_skill_ok {
            for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    charged_only,
                    elem_filter,
                    cost_reduction,
                    per_round_limit,
                    ..
                } = *tr
                    && (!charged_only || is_charged)
                    && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
                {
                    if elem_filter == DiceType::Unspecified {
                        cost = cost.reduce(cost_reduction, false);
                        break;
                    } else if (cost.elem_type == elem_filter && cost.elem_count > 0)
                        || cost.void > 0
                    {
                        cost = cost.reduce_elem(elem_filter, cost_reduction);
                        break;
                    }
                }
            }
        }
    }

    // Talent skill cost reduction (e.g. Mona GenesisOfStarsigns 212032: Normal Attack -1 Void)
    if sdef.skill_type == SkillType::Normal
        && active.talent_idx != INVALID_DEF
        && reg.cards[active.talent_idx as usize].official_id == 212032
    {
        cost = cost.reduce(1, true);
    }

    // Character & combat status cost reduction (ConductorsTopHatInEffect 301204 applies to ANY skill;
    // Northern Smoked Chicken / CashflowSupervisionInEffect 301111 / ChillingPenalty 111111 apply to Normal)
    for st in active.statuses.iter() {
        let sdef_st = &reg.statuses[st.def_idx as usize];
        let is_any_skill_omni = matches!(sdef_st.official_id, 301204 | 111157 | 172 | 303311);
        if !is_any_skill_omni && sdef.skill_type != SkillType::Normal {
            continue;
        }
        if sdef_st.official_id == 111111 && active.hp < 6 {
            continue;
        }
        if matches!(sdef_st.official_id, 215033 | 114082 | 301103) {
            continue;
        }
        for tr in sdef_st.triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                elem_filter,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && (!charged_only || is_charged)
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                if elem_filter != DiceType::Unspecified {
                    if (cost.elem_type == elem_filter && cost.elem_count > 0) || cost.void > 0 {
                        cost = cost.reduce_elem(elem_filter, cost_reduction);
                    }
                } else {
                    cost = cost.reduce(cost_reduction, !is_any_skill_omni);
                }
            }
        }
    }
    // KingsSquireStatus (301103): Elemental Skill costs -2 Omni
    if sdef.skill_type == SkillType::Elemental
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 301103)
    {
        cost = cost.reduce(2, false);
    }
    // Yae Miko RiteOfDispatch (114082): YakanEvocationSesshouSakura (14082) costs -2 Omni
    if sdef.official_id == 14082
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 114082)
    {
        cost = cost.reduce(2, false);
    }
    // Chiori doll BombasticSideeyeTamoto (116096): Chiori (1609) Normal Attack costs 1 less Omni (1/round per doll)
    if sdef.skill_type == SkillType::Normal
        && reg.characters[active.def_idx as usize].official_id == 1609
        && p.summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 116096 && sm.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // Kusava (323008): -1 Omni on skill per copy if no card played this round and memory (counter) > 0
    for sp in p.supports.iter() {
        if reg.cards[sp.def_idx as usize].official_id == 323008
            && sp.round_used == 0
            && sp.counter > 0
        {
            cost = cost.reduce(1, false);
        }
    }
    // Gladiator's Finale (312045): when only 1 alive ally remains, Normal Attack -1 Void (2/round)
    if sdef.skill_type == SkillType::Normal
        && p.alive_count() == 1
        && active.artifact_idx != INVALID_DEF
        && reg.cards[active.artifact_idx as usize].official_id == 312045
        && active.artifact_round_used < 2
    {
        cost = cost.reduce(1, true);
    }
    // Ayato KyoukaFuushiInEffect (212062): Normal Attack -2 Void
    if sdef.skill_type == SkillType::Normal
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 212062)
    {
        cost = cost.reduce(2, true);
    }
    // Sumeru City (321010): -1 Omni on skill if dice <= hands (1/round per support)
    if (p.dice.total() as usize) <= p.hands.len() {
        for sp in p.supports.iter() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                cost = cost.reduce(1, false);
            }
        }
    }
    // Stormterror's Lair (321015): -1 Omni on any skill with current cost >= 4 (1/round)
    if cost.total_dice() >= 4
        && p.supports
            .iter()
            .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    if sdef.skill_type == SkillType::Normal {
        for st in p.combat_statuses.iter() {
            let sdef_st = &reg.statuses[st.def_idx as usize];
            if sdef_st.official_id == 116073 && p.hands.len() > 1 {
                continue;
            }
            for tr in sdef_st.triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    cost_reduction,
                    ..
                } = *tr
                {
                    cost = cost.reduce(cost_reduction, false);
                }
            }
        }
    }
    // Abyss Herald CurseOfTheUndercurrent (122033): +1 Omni cost on Elemental or Burst
    if matches!(sdef.skill_type, SkillType::Elemental | SkillType::Burst)
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 122033)
    {
        if cost.aligned > 0 {
            cost.aligned = cost.aligned.saturating_add(1);
        } else if cost.elem_count > 0 {
            cost.elem_count = cost.elem_count.saturating_add(1);
        } else {
            cost.void = cost.void.saturating_add(1);
        }
    }
    cost
}

#[inline(always)]
pub(super) fn consume_skill_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    skill_type: SkillType,
    base_cost: DiceCost,
    pre_dice_total: u8,
) {
    if (p.listen_mask & event_mask::HAS_SKILL_COST_MOD) == 0 {
        return;
    }
    consume_skill_cost_modifiers_slow(reg, p, skill_type, base_cost, pre_dice_total);
}

#[cold]
#[inline(never)]
fn consume_skill_cost_modifiers_slow(
    reg: &Registry,
    p: &mut PlayerState,
    skill_type: SkillType,
    base_cost: DiceCost,
    pre_dice_total: u8,
) {
    // Gladiator's Finale (312045): consume 1 of 2/round on Normal Attack when alive_count == 1
    if skill_type == SkillType::Normal && p.alive_count() == 1 {
        let act = p.active_mut();
        if act.artifact_idx != INVALID_DEF
            && reg.cards[act.artifact_idx as usize].official_id == 312045
            && act.artifact_round_used < 2
        {
            act.artifact_round_used += 1;
        }
    }
    // Ayato KyoukaFuushiInEffect (212062): consume on Normal Attack
    if skill_type == SkillType::Normal {
        let act_i = p.active_idx as usize;
        if let Some(kf_pos) = p.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 212062)
        {
            p.characters[act_i].statuses.remove(kf_pos);
            recompute_listen_mask(reg, p);
        }
    }
    // Sumeru City (321010): consume 1/round per support on skill if pre-payment dice <= hands
    if (pre_dice_total as usize) <= p.hands.len() {
        for sp in p.supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                sp.round_used = 1;
            }
        }
    }
    // Kusava (323008): consume 1 memory per copy on skill if no card played this round
    for sp in p.supports.iter_mut() {
        if reg.cards[sp.def_idx as usize].official_id == 323008
            && sp.round_used == 0
            && sp.counter > 0
        {
            sp.counter -= 1;
        }
    }
    // Linnea MasterAdventurer (216141): consume 1/round -2 Void on CaptureProtocol (16141)
    if skill_type == SkillType::Normal {
        let act = p.active_mut();
        if reg.characters[act.def_idx as usize].official_id == 1614
            && act.talent_idx != INVALID_DEF
            && reg.cards[act.talent_idx as usize].official_id == 216141
            && act.talent_round_used == 0
        {
            act.talent_round_used += 1;
        }
    }
    // Abyss Herald CurseOfTheUndercurrent (122033): consume 1 usage on Elemental or Burst
    if matches!(skill_type, SkillType::Elemental | SkillType::Burst)
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 122033)
    {
        let mut rem = false;
        if let Some(st_mut) = p.combat_statuses.get_mut(pos) {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            p.combat_statuses.remove(pos);
            recompute_listen_mask(reg, p);
        }
    }
    if skill_type == SkillType::Elemental
        && (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
    {
        let act = p.active_mut();
        if act.artifact_idx != INVALID_DEF
            && matches!(
                reg.cards[act.artifact_idx as usize].official_id,
                312025 | 312026
            )
            && act.artifact_match_used > 0
        {
            let deduct = act.artifact_match_used.min(base_cost.total_dice());
            act.artifact_match_used -= deduct;
        }
    }
    // Skirk SevenphaseFlash (111162) & Gladiator's Triumphus (312029)
    if skill_type == SkillType::Normal
        && (p.special_flags & (special_flag::HAS_SEVENPHASE_FLASH | special_flag::HAS_GLADIATOR))
            != 0
    {
        let sf = p.special_flags;
        let hands_len = p.hands.len();
        let act = p.active_mut();
        if (sf & special_flag::HAS_SEVENPHASE_FLASH) != 0
            && act.special_energy > 0
            && act
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 111162)
        {
            let deduct = act.special_energy.min(2);
            act.special_energy -= deduct;
        }
        if (sf & special_flag::HAS_GLADIATOR) != 0
            && hands_len <= 2
            && act.artifact_idx != INVALID_DEF
            && reg.cards[act.artifact_idx as usize].official_id == 312029
            && act.artifact_round_used == 0
        {
            act.artifact_round_used += 1;
        }
    }
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return;
    }
    let pre_dice_even = skill_type == SkillType::Normal && p.can_charged;
    let active = p.active_mut();
    if active.weapon_idx != INVALID_DEF {
        for tr in reg.cards[active.weapon_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                per_round_limit,
                ..
            } = *tr
                && (!charged_only || pre_dice_even)
                && (per_round_limit == 0 || active.weapon_round_used < per_round_limit)
                && (!charged_only || base_cost.void > 0)
            {
                active.weapon_round_used += 1;
                break;
            }
        }
    }
    if active.artifact_idx != INVALID_DEF {
        let art_id = reg.cards[active.artifact_idx as usize].official_id;
        let art_skill_ok = match art_id {
            312012 => skill_type == SkillType::Normal,
            312013 => skill_type == SkillType::Elemental,
            _ => true,
        };
        if art_skill_ok {
            for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    charged_only,
                    elem_filter,
                    per_round_limit,
                    ..
                } = *tr
                    && (!charged_only || pre_dice_even)
                    && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified
                        || (base_cost.elem_type == elem_filter && base_cost.elem_count > 0)
                        || base_cost.void > 0)
                {
                    active.artifact_round_used += 1;
                    break;
                }
            }
        }
    }

    let mut removed_any = false;
    {
        let mut i = 0;
        while i < active.statuses.len() {
            let st = active.statuses.as_slice()[i];
            let st_oid = reg.statuses[st.def_idx as usize].official_id;
            if matches!(st_oid, 114082 | 301103) {
                let consume_this = (st_oid == 301103 && skill_type == SkillType::Elemental)
                    || (st_oid == 114082
                        && skill_type == SkillType::Elemental
                        && reg.characters[active.def_idx as usize].official_id == 1408);
                if consume_this {
                    active.statuses.remove(i);
                    removed_any = true;
                } else {
                    i += 1;
                }
                continue;
            }
            let is_any_skill = matches!(st_oid, 301204 | 111157 | 172 | 303311);
            if !is_any_skill && skill_type != SkillType::Normal {
                i += 1;
                continue;
            }
            let mut remove = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    charged_only,
                    elem_filter,
                    per_round_limit,
                    consume_usage,
                    ..
                } = *tr
                    && (!charged_only || pre_dice_even)
                    && (per_round_limit == 0 || st.round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified
                        || (base_cost.elem_type == elem_filter && base_cost.elem_count > 0))
                    && (consume_usage || per_round_limit > 0)
                {
                    let st_mut = active.statuses.get_mut(i).unwrap();
                    if per_round_limit > 0 {
                        st_mut.round_used += 1;
                    }
                    if consume_usage {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    break;
                }
            }
            if remove {
                active.statuses.remove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }
    }
    // Chiori doll BombasticSideeyeTamoto (116096): consume on Chiori Normal Attack (1/round)
    if skill_type == SkillType::Normal
        && reg.characters[p.active().def_idx as usize].official_id == 1609
        && let Some(sm_mut) = p
            .summons
            .iter_mut()
            .find(|sm| reg.summons[sm.def_idx as usize].official_id == 116096 && sm.round_used == 0)
    {
        sm_mut.round_used += 1;
    }
    // Stormterror's Lair (321015): consume on skill with base_cost >= 4
    if base_cost.total_dice() >= 4
        && let Some(pos) = p.supports.iter().position(|sp| {
            reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0
        })
    {
        let mut rem = false;
        if let Some(sp_mut) = p.supports.get_mut(pos) {
            sp_mut.round_used += 1;
            if sp_mut.usage != 255 {
                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                if sp_mut.usage == 0 {
                    rem = true;
                }
            }
        }
        if rem {
            p.supports.remove(pos);
            removed_any = true;
        }
    }
    if skill_type == SkillType::Normal {
        let hands_len = p.hands.len();
        let mut ci = 0;
        while ci < p.combat_statuses.len() {
            let st = p.combat_statuses.as_slice()[ci];
            let sdef_st = &reg.statuses[st.def_idx as usize];
            if sdef_st.official_id == 116073 && hands_len > 1 {
                ci += 1;
                continue;
            }
            let mut remove = false;
            for tr in sdef_st.triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    consume_usage: true,
                    ..
                } = *tr
                {
                    let st_mut = p.combat_statuses.get_mut(ci).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                    break;
                }
            }
            if remove {
                p.combat_statuses.remove(ci);
                removed_any = true;
            } else {
                ci += 1;
            }
        }
    }
    if removed_any {
        recompute_listen_mask(reg, p);
    }
}
