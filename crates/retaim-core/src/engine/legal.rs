// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Unified legal action enumeration (`legal_actions` and `legal_action_mask`) and play filters.

use super::*;

pub(super) fn card_passes_filter(
    reg: &Registry,
    state: &GameState,
    who: u8,
    cdef: &crate::card_def::CardDef,
) -> bool {
    let p = &state.players[who as usize];
    let opp = &state.players[(who ^ 1) as usize];
    if cdef.official_id == 124051
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 124053)
    {
        return false;
    }
    match cdef.play_filter {
        CardPlayFilter::None => true,
        CardPlayFilter::NeedAlive2 => p.alive_count() >= 2,
        CardPlayFilter::NeedActiveEnergyNotFull => {
            let act = p.active();
            act.is_alive() && act.energy < act.max_energy
        }
        CardPlayFilter::NeedCalxsArts => {
            let act = p.active();
            act.is_alive()
                && act.energy < act.max_energy
                && p.characters
                    .iter()
                    .enumerate()
                    .any(|(i, c)| i != p.active_idx as usize && c.is_alive() && c.energy > 0)
        }
        CardPlayFilter::NeedWeaponOrArtifact => p.characters.iter().any(|c| {
            c.is_alive() && (c.weapon_idx != INVALID_DEF || c.artifact_idx != INVALID_DEF)
        }),
        CardPlayFilter::NeedZeroDice => p.dice.total() == 0,
        CardPlayFilter::NeedTwoTalentsR1 => state.round > 1 || p.initial_talent_kinds() >= 2,
        CardPlayFilter::NeedThreeElements => team_elem_mask(reg, p).count_ones() >= 3,
        CardPlayFilter::NeedPyroElectroOnly => {
            let m = team_elem_mask(reg, p);
            let pe = (1u8 << DiceType::Pyro.idx()) | (1u8 << DiceType::Electro.idx());
            m == pe
        }
        CardPlayFilter::NeedDendroReaction => {
            p.combat_statuses
                .iter()
                .any(|s| s.def_idx == reg.dendro_core_idx || s.def_idx == reg.catalyze_field_idx)
                || p.summons.iter().any(|s| {
                    s.def_idx == reg.bountiful_core_idx || s.def_idx == reg.burning_flame_summon_idx
                })
        }
        CardPlayFilter::NeedAllyDefeated => p.has_defeated_this_round(),
        CardPlayFilter::NeedEquippedWeapon => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.weapon_idx != INVALID_DEF),
        CardPlayFilter::NeedEquippedArtifact => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.artifact_idx != INVALID_DEF),
        CardPlayFilter::NeedEquippedTechnique => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.technique_idx != INVALID_DEF),
        CardPlayFilter::NeedMySummon => !p.summons.is_empty(),
        CardPlayFilter::NeedOppSummon => !opp.summons.is_empty(),
        CardPlayFilter::NeedTwoTotalSummons => p.summons.len() + opp.summons.len() >= 2,
        CardPlayFilter::NeedMySupport => !p.supports.is_empty(),
        CardPlayFilter::NeedOppEntities4 => opp.summons.len() + opp.supports.len() >= 4,
        CardPlayFilter::NeedOppHandsGt5 => opp.hands.len() > 5,
        CardPlayFilter::NeedAnyEnergyNotFull => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.energy < c.max_energy),
        CardPlayFilter::NeedAnyInjured => {
            p.characters.iter().any(|c| c.is_alive() && c.hp < c.max_hp)
        }
        CardPlayFilter::NeedSameAttrPair => {
            let mut elems = [0u8; 8];
            let mut weapons = [0u8; 6];
            let mut nations = [0u8; 8];
            let mut ok = false;
            for ch in &p.characters {
                let cd = &reg.characters[ch.def_idx as usize];
                let ei = cd.element.idx();
                if ei < 8 {
                    elems[ei] += 1;
                    if elems[ei] >= 2 {
                        ok = true;
                    }
                }
                for (w, wc) in weapons.iter_mut().enumerate() {
                    if (cd.tags & (1 << w)) != 0 {
                        *wc += 1;
                        if *wc >= 2 {
                            ok = true;
                        }
                    }
                }
                for (n, nc) in nations.iter_mut().enumerate() {
                    if (cd.tags & (1 << (8 + n))) != 0 {
                        *nc += 1;
                        if *nc >= 2 {
                            ok = true;
                        }
                    }
                }
            }
            ok
        }
        CardPlayFilter::NeedTargetNoNightsoul => true,
        CardPlayFilter::NeedHandCost3 => p.hands.iter().any(|h| {
            let eff = (i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                + i32::from(h.cost_delta))
            .max(0);
            eff == 3
        }),
        CardPlayFilter::NeedAllNotSatiated => p
            .characters
            .iter()
            .filter(|c| c.is_alive())
            .all(|c| !c.satiated),
        CardPlayFilter::NeedActiveNeferNotDisabled => {
            let act = p.active();
            act.is_alive()
                && reg.characters[act.def_idx as usize].official_id == 1712
                && !act.statuses.iter().any(|st| {
                    reg.statuses[st.def_idx as usize]
                        .triggers
                        .iter()
                        .any(|t| matches!(t, TriggerKind::DisableSkill))
                })
        }
        CardPlayFilter::NeedNoLumiSummon => !p.summons.iter().any(|sm| {
            matches!(
                reg.summons[sm.def_idx as usize].official_id,
                116141 | 116142
            )
        }),
        CardPlayFilter::NeedActiveTarget => true,
        CardPlayFilter::NeedPankration => p.dice.total() >= 8 && !opp.declared_end,
    }
}

pub(super) fn char_matches_equipment(
    reg: &Registry,
    p: &PlayerState,
    char_idx: usize,
    card_def: &crate::card_def::CardDef,
) -> bool {
    let ch = &p.characters[char_idx];
    if !ch.is_alive() {
        return false;
    }
    let ch_def = &reg.characters[ch.def_idx as usize];
    if card_def.weapon_tag != 0 && (ch_def.tags & card_def.weapon_tag) == 0 {
        return false;
    }
    if card_def.talent_char_id != 0 {
        let ch_id = ch_def.official_id;
        let matches_talent = ch_id == card_def.talent_char_id
            || (card_def.talent_char_id == 1116 && ch_id == 6605)
            || (card_def.talent_char_id == 1211 && ch_id == 1212)
            || (card_def.talent_char_id == 2102 && ch_id == 6301)
            || (card_def.talent_char_id == 2602 && matches!(ch_id, 6601..=6604));
        if !matches_talent {
            return false;
        }
        if card_def.play_filter == CardPlayFilter::NeedActiveTarget
            && p.active_idx as usize != char_idx
        {
            return false;
        }
        // Combat-action talent requires active non-frozen character;
        // Lightning Stiletto (Event) can target any alive non-frozen Keqing.
        if !card_def.is_fast {
            if is_skill_disabled(reg, ch) {
                return false;
            }
            if card_def.official_id != CARD_LIGHTNING_STILETTO && p.active_idx as usize != char_idx
            {
                return false;
            }
        }
    }
    !(card_def.play_filter == CardPlayFilter::NeedTargetNoNightsoul
        && ch
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].is_nightsoul))
}

#[inline]
pub fn reroll_preset_to_keep_mask(reg: &Registry, p: &PlayerState, preset: u8) -> u8 {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_bit = 1u8 << active_elem.idx();
    let team_mask = team_elem_mask(reg, p);
    match preset {
        0 => 0x7F,
        1 => active_bit,
        2 => team_mask,
        3 => {
            let mut m = team_mask;
            for idx in 0..7 {
                if p.dice.count_idx(idx) >= 2 {
                    m |= 1 << idx;
                }
            }
            m
        }
        4 => {
            active_bit
                | (1 << reg.characters[p.characters[0].def_idx as usize]
                    .element
                    .idx())
        }
        5 => {
            active_bit
                | (1 << reg.characters[p.characters[1].def_idx as usize]
                    .element
                    .idx())
        }
        6 => {
            active_bit
                | (1 << reg.characters[p.characters[2].def_idx as usize]
                    .element
                    .idx())
        }
        7..=13 => 1u8 << (preset - 7),
        _ => team_mask,
    }
}

/// Single source of truth for legal action enumeration; monomorphized into both `legal_actions` and `legal_action_mask`.
#[inline(always)]
pub(super) fn emit_legal_actions(reg: &Registry, state: &GameState, mut emit: impl FnMut(Action)) {
    match state.waiting {
        WaitingFor::GameOver => {}
        WaitingFor::InitHands { .. } => {
            for mask in 0..32u8 {
                emit(Action::SwitchHands(mask));
            }
        }
        WaitingFor::InitActive { .. } => {
            for idx in 0..MAX_CHARS as u8 {
                emit(Action::ChooseActive(idx));
            }
        }
        WaitingFor::DefeatedSwitch { who, .. } => {
            let p = &state.players[who as usize];
            for idx in 0..MAX_CHARS as u8 {
                if p.characters[idx as usize].is_alive() {
                    emit(Action::ChooseActive(idx));
                }
            }
        }
        WaitingFor::Reroll { who, .. } => {
            let p = &state.players[who as usize];
            let mut seen = 0u128;
            let mut present_mask = 0u8;
            let mut pairs_mask = 0u8;
            for idx in 0..7 {
                let cnt = p.dice.count_idx(idx);
                if cnt > 0 {
                    present_mask |= 1 << idx;
                    if cnt >= 2 {
                        pairs_mask |= 1 << idx;
                    }
                }
            }
            let active_bit = 1u8 << reg.characters[p.active().def_idx as usize].element.idx();
            let tmask = team_elem_mask(reg, p);
            let e0 = 1u8
                << reg.characters[p.characters[0].def_idx as usize]
                    .element
                    .idx();
            let e1 = 1u8
                << reg.characters[p.characters[1].def_idx as usize]
                    .element
                    .idx();
            let e2 = 1u8
                << reg.characters[p.characters[2].def_idx as usize]
                    .element
                    .idx();
            let presets: [u8; 14] = [
                0x7F,
                active_bit,
                tmask,
                tmask | pairs_mask,
                active_bit | e0,
                active_bit | e1,
                active_bit | e2,
                1 << 0,
                1 << 1,
                1 << 2,
                1 << 3,
                1 << 4,
                1 << 5,
                1 << 6,
            ];
            for (preset, &keep) in presets.iter().enumerate() {
                let bit = 1u128 << (keep & present_mask);
                if (seen & bit) == 0 {
                    seen |= bit;
                    emit(Action::RerollPreset(preset as u8));
                }
            }
        }
        WaitingFor::Action { who } => {
            let p = &state.players[who as usize];
            let opp = &state.players[(who ^ 1) as usize];
            let active = p.active();
            let active_def = &reg.characters[active.def_idx as usize];
            let active_elem = active_def.element;

            // 1. Active character skills (O(1) pre-resolved DefIdx lookup)
            if (p.special_flags & special_flag::HAS_FROZEN_OR_DISABLE) == 0
                || !is_skill_disabled(reg, active)
            {
                for (slot, &sidx) in active_def.skill_idxs.iter().take(4).enumerate() {
                    let sdef = &reg.skills[sidx as usize];
                    if sdef.skill_type == SkillType::Passive
                        || sdef.is_prepared
                        || (sdef.only_char_id != 0 && sdef.only_char_id != active_def.official_id)
                        || (sdef.once_per_round && (active.elem_skill_used_round & 0x0F) > 0)
                        || (sdef.official_id == 14182
                            && (active.elem_skill_used_round & 0x0F) > 0
                            && active.energy == 0)
                        || (sdef.forbid_status_idx != INVALID_DEF
                            && active
                                .statuses
                                .iter()
                                .any(|st| st.def_idx == sdef.forbid_status_idx))
                    {
                        continue;
                    }
                    let eff_cost = compute_skill_cost(reg, p, sdef);
                    let avail_energy = if sdef.uses_special_energy {
                        active.special_energy
                    } else {
                        active.energy
                    };
                    if p.dice.can_pay(eff_cost, avail_energy, p.legend_used) {
                        emit(Action::UseSkill(slot as u8));
                    }
                }
            }

            // 2. Hand cards & Elemental Tuning
            let has_tunable_die = p.dice.has_non_omni_other_than(active_elem);
            let has_card_cost_mod = (p.listen_mask & event_mask::HAS_CARD_COST_MOD) != 0;
            let has_disable = (p.special_flags & special_flag::HAS_FROZEN_OR_DISABLE) != 0;

            for (hand_idx, hc) in p.hands.iter().enumerate() {
                let cdef = &reg.cards[hc.def_idx as usize];
                if card_passes_filter(reg, state, who, cdef) {
                    let target_dep_cost = has_card_cost_mod
                        && (cdef.talent_char_id != 0
                            || cdef.official_id == CARD_LIGHTNING_STILETTO);
                    let base_can_pay = if target_dep_cost {
                        true
                    } else {
                        let eff_cost = if hc.cost_delta == 0 && !has_card_cost_mod {
                            cdef.cost
                        } else {
                            compute_card_cost_for_target(reg, p, *hc, 0)
                        };
                        p.dice.can_pay(eff_cost, active.energy, p.legend_used)
                    };
                    if base_can_pay {
                        if cdef.target_kind == CardTargetKind::None {
                            emit(Action::PlayCard {
                                hand_idx: hand_idx as u8,
                                target_slot: 0,
                            });
                        } else {
                            for c in 0..MAX_CHARS {
                                let valid_target = match cdef.target_kind {
                                    CardTargetKind::None => false,
                                    CardTargetKind::MyAliveChar => {
                                        let ch = &p.characters[c];
                                        ch.is_alive() && (!cdef.is_food || !ch.satiated)
                                    }
                                    CardTargetKind::MyInjuredChar => {
                                        let ch = &p.characters[c];
                                        ch.is_alive()
                                            && ch.hp < ch.max_hp
                                            && (!cdef.is_food || !ch.satiated)
                                    }
                                    CardTargetKind::MyMatchingChar => {
                                        char_matches_equipment(reg, p, c, cdef)
                                    }
                                    CardTargetKind::MyStandbyChar => {
                                        let ch = &p.characters[c];
                                        c != p.active_idx as usize
                                            && ch.is_alive()
                                            && (!has_disable || !is_skill_disabled(reg, ch))
                                    }
                                    CardTargetKind::MyDefeatedChar => !p.characters[c].is_alive(),
                                    CardTargetKind::MyMonsterChar => {
                                        let ch = &p.characters[c];
                                        ch.is_alive()
                                            && (reg.characters[ch.def_idx as usize].tags
                                                & crate::types::char_tag::MONSTER)
                                                != 0
                                    }
                                    CardTargetKind::OppAliveChar => opp.characters[c].is_alive(),
                                };
                                if valid_target {
                                    let t = (c + 1) as u8;
                                    if !target_dep_cost
                                        || p.dice.can_pay(
                                            compute_card_cost_for_target(reg, p, *hc, t),
                                            active.energy,
                                            p.legend_used,
                                        )
                                    {
                                        emit(Action::PlayCard {
                                            hand_idx: hand_idx as u8,
                                            target_slot: t,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                if has_tunable_die && (hc.conductive & NO_TUNING_BIT) == 0 {
                    emit(Action::ElementalTuning {
                        hand_idx: hand_idx as u8,
                        burn_die: DiceType::Unspecified,
                    });
                }
            }

            // 3. Switch Active (target-aware so Ayaka 211051 etc. reduce cost for specific target)
            let has_switch_mod = (p.listen_mask & event_mask::HAS_SWITCH_MOD) != 0
                || (opp.listen_mask & event_mask::HAS_OPP_SWITCH_MOD) != 0;
            if !has_switch_mod {
                if p.dice.total() > 0 {
                    for c in 0..MAX_CHARS as u8 {
                        if c != p.active_idx && p.characters[c as usize].is_alive() {
                            emit(Action::SwitchActive(c));
                        }
                    }
                }
            } else {
                for c in 0..MAX_CHARS as u8 {
                    if c != p.active_idx && p.characters[c as usize].is_alive() {
                        let (sw_cost, _) = compute_switch_modifiers(reg, p, opp, Some(c));
                        if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
                            emit(Action::SwitchActive(c));
                        }
                    }
                }
            }

            // 4. Declare End
            emit(Action::DeclareEnd);
        }
    }
}

/// Populate `out` with all legal actions for the current decision point (zero allocation).
pub fn legal_actions(reg: &Registry, state: &GameState, out: &mut ActionBuf) {
    out.clear();
    emit_legal_actions(reg, state, |act| {
        out.push(act);
    });
}

/// Compute a 104-bit legal action bitmask in a single `u128` register (zero array writes).
#[inline]
pub fn legal_action_bits(reg: &Registry, state: &GameState) -> u128 {
    let mut bits = 0u128;
    emit_legal_actions(reg, state, |act| {
        if let Some(idx) = act.to_index() {
            bits |= 1u128 << idx;
        }
    });
    bits
}

/// Fill a flat `[bool; ACTION_SPACE_SIZE]` mask directly from `legal_action_bits`.
#[inline]
pub fn legal_action_mask(reg: &Registry, state: &GameState, mask: &mut [bool; ACTION_SPACE_SIZE]) {
    let bits = legal_action_bits(reg, state);
    for (idx, slot) in mask.iter_mut().enumerate() {
        *slot = ((bits >> idx) & 1) != 0;
    }
}

pub(super) fn pick_canonical_tuning_die(reg: &Registry, p: &PlayerState) -> Option<DiceType> {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_idx = active_elem.idx();
    let tmask = team_elem_mask(reg, p);

    for idx in 0..7 {
        if idx != active_idx && (tmask & (1 << idx)) == 0 && p.dice.count_idx(idx) > 0 {
            return Some(DiceType::from_idx(idx));
        }
    }
    let mut best: Option<(usize, u8)> = None;
    for idx in 0..7 {
        let c = p.dice.count_idx(idx);
        if idx != active_idx && c > 0 && (best.is_none() || c < best.unwrap().1) {
            best = Some((idx, c));
        }
    }
    best.map(|(idx, _)| DiceType::from_idx(idx))
}
