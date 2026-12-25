// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Bidirectional mapping between `genius-invokation` Protobuf actions/requests/responses
// and Retaim's unified 122-action RL index space (`0..ACTION_SPACE_SIZE`).

use retaim_core::REGISTRY_V2;
use retaim_core::action::{
    ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_MULLIGAN_BASE, IDX_PLAY_BASE, IDX_REROLL_BASE,
    IDX_SELECT_BASE, IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE,
    NUM_REROLL_PRESETS, PLAY_TARGETS_PER_CARD,
};
use retaim_core::v2::types::{INVALID_SKILL, SkillKind, TriggerOn, tag_bit};

use crate::pb;

/// Populate `mask_out` strictly from live server `pb::Request` validity and return compact `u128` bits.
pub fn fill_mask_from_pb_request(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) -> u128 {
    mask_out.fill(false);
    if state.player.len() < 2 {
        return 0;
    }
    let me = my_who & 1;
    let opp = me ^ 1;
    let p_me = &state.player[me];
    let p_opp = &state.player[opp];

    if let Some(r) = req {
        match &r.request {
            Some(pb::request::Request::Action(act_req)) => {
                for a in &act_req.action {
                    if a.validity != pb::ActionValidity::Valid as i32 {
                        continue;
                    }
                    if let Some(idx) = pb_action_to_rl_index(p_me, p_opp, a) {
                        mask_out[idx] = true;
                    }
                }
            }
            Some(pb::request::Request::ChooseActive(ca)) => {
                for &cid in &ca.candidate_ids {
                    if let Some(slot) = p_me.character.iter().position(|c| c.id == cid)
                        && slot < 3
                    {
                        mask_out[IDX_SWITCH_BASE + slot] = true;
                    }
                }
            }
            Some(pb::request::Request::SwitchHands(_)) => {
                let n = p_me.hand_card.len().min(5);
                mask_out[IDX_MULLIGAN_BASE..IDX_MULLIGAN_BASE + (1usize << n)].fill(true);
            }
            Some(pb::request::Request::RerollDice(_)) => {
                mask_out[IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS].fill(true);
            }
            Some(pb::request::Request::SelectCard(sc)) => {
                let n = sc.candidate_definition_ids.len().clamp(1, 5);
                mask_out[IDX_SELECT_BASE..IDX_SELECT_BASE + n].fill(true);
            }
            Some(pb::request::Request::SelectOption(so)) => {
                let n = so.options.len().clamp(1, 5);
                mask_out[IDX_SELECT_BASE..IDX_SELECT_BASE + n].fill(true);
            }
            None => {}
        }
    }

    let mut bits = 0u128;
    for (i, &ok) in mask_out.iter().enumerate() {
        if ok {
            bits |= 1u128 << i;
        }
    }
    bits
}

/// Compute the 7-bit element keep mask directly from live `pb::PlayerState` characters for
/// reroll preset `0..16` (matches `retaim_core::v2::rl::reroll_preset_to_keep_mask_v2`).
pub fn pb_reroll_preset_to_keep_mask(pm: &pb::PlayerState, preset: u8) -> u8 {
    let mut team_mask = 0u8;
    let mut standby_mask = 0u8;
    let mut active_bit = 0u8;
    let mut slot_bits = [0u8; 3];
    for (ci, ch) in pm.character.iter().take(3).enumerate() {
        let Some(cidx) = REGISTRY_V2.find_char(ch.definition_id as u32) else {
            continue;
        };
        let elem = tag_bit::element_from_tags(REGISTRY_V2.characters[cidx as usize].tags);
        if elem.is_basic_elem() {
            let bit = 1u8 << ((elem as u8) - 1);
            slot_bits[ci] = bit;
            if !ch.defeated && ch.health > 0 {
                team_mask |= bit;
                if pm.active_character_id != Some(ch.id) {
                    standby_mask |= bit;
                }
            }
            if pm.active_character_id == Some(ch.id) {
                active_bit = bit;
            }
        }
    }
    match preset {
        0 => 0x7F,
        1 => active_bit,
        2 => team_mask,
        3 => {
            let mut m = team_mask;
            let mut counts = [0u8; 7];
            for &d in &pm.dice {
                if (1..=7).contains(&d) {
                    counts[(d - 1) as usize] = counts[(d - 1) as usize].saturating_add(1);
                }
            }
            for (idx, &cnt) in counts.iter().enumerate() {
                if cnt >= 2 {
                    m |= 1u8 << idx;
                }
            }
            m
        }
        4 => active_bit | slot_bits[0],
        5 => active_bit | slot_bits[1],
        6 => active_bit | slot_bits[2],
        7..=13 => 1u8 << (preset - 7),
        14 => 0x00,
        15 => standby_mask,
        _ => team_mask,
    }
}

/// Convert a neural RL action index (`0..ACTION_SPACE_SIZE`) into a guaranteed-legal `pb::Response`
/// for any of the 6 upstream RPC prompts (`ChooseActive`, `SwitchHands`, `RerollDice`, `Action`,
/// `SelectCard`, `SelectOption`).
pub fn rl_index_to_pb_response(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    chosen_rl_idx: usize,
) -> pb::Response {
    rl_index_to_pb_response_with_pv(state, my_who, req, chosen_rl_idx, None)
}

/// Extract concrete 1-based `sub_target` slot (`1..=4`) from a protobuf action
/// (`targets[1]` for `PlayCard` with `>= 2` targets; `target_ids[0]` for `UseSkill`).
pub(crate) fn pb_action_sub_target(
    pm: &pb::PlayerState,
    po: &pb::PlayerState,
    a: &pb::Action,
) -> u8 {
    match a.action.as_ref() {
        Some(pb::action::Action::PlayCard(pc)) if pc.target_ids.len() >= 2 => {
            pb_target_slot(pm, po, pc.target_ids[1]) as u8
        }
        Some(pb::action::Action::UseSkill(sk)) if !sk.target_ids.is_empty() => {
            pb_target_slot(pm, po, sk.target_ids[0]) as u8
        }
        _ => 0,
    }
}

/// PV-aware variant of [`rl_index_to_pb_response`] passing SO-ISMCTS's predicted next action
/// to [`crate::dice_opt::choose_optimal_used_dice_with_pv`].
pub fn rl_index_to_pb_response_with_pv(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    chosen_rl_idx: usize,
    pv_followup_rl_idx: Option<usize>,
) -> pb::Response {
    rl_index_to_pb_response_with_pv_and_sub(
        state,
        my_who,
        req,
        chosen_rl_idx,
        0,
        pv_followup_rl_idx,
    )
}

/// Sub-target- and PV-aware variant of [`rl_index_to_pb_response`].
/// When `chosen_sub_target != 0`, prefers the exact legal `pb::Action` matching
/// `(chosen_rl_idx, chosen_sub_target)` regardless of protobuf request ordering;
/// otherwise falls back cleanly to `chosen_sub_target == 0` matching.
pub fn rl_index_to_pb_response_with_pv_and_sub(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    chosen_rl_idx: usize,
    chosen_sub_target: u8,
    pv_followup_rl_idx: Option<usize>,
) -> pb::Response {
    let me = my_who & 1;
    let opp = me ^ 1;
    let p_me = state.player.get(me);
    let p_opp = state.player.get(opp);

    match (req.request.as_ref(), p_me) {
        (Some(pb::request::Request::Action(act_req)), Some(pm)) => {
            if let Some(po) = p_opp {
                if chosen_sub_target != 0 {
                    for (i, a) in act_req.action.iter().enumerate() {
                        if a.validity == pb::ActionValidity::Valid as i32
                            && pb_action_to_rl_index(pm, po, a) == Some(chosen_rl_idx)
                            && pb_action_sub_target(pm, po, a) == chosen_sub_target
                        {
                            return pb::Response {
                                response: Some(pb::response::Response::Action(
                                    pb::ActionResponse {
                                        chosen_action_index: i as i32,
                                        used_dice:
                                            crate::dice_opt::choose_optimal_used_dice_with_pv(
                                                pm,
                                                po,
                                                act_req,
                                                a,
                                                pv_followup_rl_idx,
                                            ),
                                    },
                                )),
                            };
                        }
                    }
                }
                let mut first_match: Option<(usize, &pb::Action)> = None;
                for (i, a) in act_req.action.iter().enumerate() {
                    if a.validity == pb::ActionValidity::Valid as i32
                        && pb_action_to_rl_index(pm, po, a) == Some(chosen_rl_idx)
                    {
                        let is_self_skill = matches!(
                            a.action.as_ref(),
                            Some(pb::action::Action::UseSkill(sk))
                                if !sk.target_ids.is_empty()
                                    && sk.target_ids.first().copied() == pm.active_character_id
                        );
                        if !is_self_skill {
                            return pb::Response {
                                response: Some(pb::response::Response::Action(
                                    pb::ActionResponse {
                                        chosen_action_index: i as i32,
                                        used_dice:
                                            crate::dice_opt::choose_optimal_used_dice_with_pv(
                                                pm,
                                                po,
                                                act_req,
                                                a,
                                                pv_followup_rl_idx,
                                            ),
                                    },
                                )),
                            };
                        }
                        if first_match.is_none() {
                            first_match = Some((i, a));
                        }
                    }
                }
                if let Some((i, a)) = first_match {
                    return pb::Response {
                        response: Some(pb::response::Response::Action(pb::ActionResponse {
                            chosen_action_index: i as i32,
                            used_dice: crate::dice_opt::choose_optimal_used_dice_with_pv(
                                pm,
                                po,
                                act_req,
                                a,
                                pv_followup_rl_idx,
                            ),
                        })),
                    };
                }
            }
        }
        (Some(pb::request::Request::ChooseActive(ca)), Some(pm)) => {
            if (IDX_SWITCH_BASE..IDX_SKILL_BASE).contains(&chosen_rl_idx)
                && let Some(ch) = pm.character.get(chosen_rl_idx - IDX_SWITCH_BASE)
                && ca.candidate_ids.contains(&ch.id)
            {
                return pb::Response {
                    response: Some(pb::response::Response::ChooseActive(
                        pb::ChooseActiveResponse {
                            active_character_id: ch.id,
                        },
                    )),
                };
            }
        }
        (Some(pb::request::Request::SwitchHands(_)), Some(pm)) => {
            if (IDX_MULLIGAN_BASE..IDX_MULLIGAN_BASE + 32).contains(&chosen_rl_idx) {
                let mask = chosen_rl_idx - IDX_MULLIGAN_BASE;
                let removed: Vec<i32> = pm
                    .hand_card
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i < 5 && ((mask & (1 << i)) != 0))
                    .map(|(_, c)| c.id)
                    .collect();
                return pb::Response {
                    response: Some(pb::response::Response::SwitchHands(
                        pb::SwitchHandsResponse {
                            removed_hand_ids: removed,
                        },
                    )),
                };
            }
        }
        (Some(pb::request::Request::RerollDice(_)), Some(pm))
            if (IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS).contains(&chosen_rl_idx) =>
        {
            let preset = (chosen_rl_idx - IDX_REROLL_BASE) as u8;
            let keep_mask = pb_reroll_preset_to_keep_mask(pm, preset);
            let to_reroll: Vec<i32> = pm
                .dice
                .iter()
                .copied()
                .filter(|&d| {
                    if d == pb::DiceType::Omni as i32 || d <= 0 || d > 7 {
                        false
                    } else {
                        (keep_mask & (1u8 << (d - 1))) == 0
                    }
                })
                .collect();
            return pb::Response {
                response: Some(pb::response::Response::RerollDice(pb::RerollDiceResponse {
                    dice_to_reroll: to_reroll,
                })),
            };
        }
        (Some(pb::request::Request::SelectCard(sc)), _)
            if (IDX_SELECT_BASE..IDX_SELECT_BASE + 5).contains(&chosen_rl_idx) =>
        {
            let choice = chosen_rl_idx - IDX_SELECT_BASE;
            if let Some(&def_id) = sc.candidate_definition_ids.get(choice) {
                return pb::Response {
                    response: Some(pb::response::Response::SelectCard(pb::SelectCardResponse {
                        selected_definition_id: def_id,
                    })),
                };
            }
        }
        (Some(pb::request::Request::SelectOption(so)), _)
            if (IDX_SELECT_BASE..IDX_SELECT_BASE + 5).contains(&chosen_rl_idx) =>
        {
            let choice = chosen_rl_idx - IDX_SELECT_BASE;
            if choice < so.options.len().max(1) {
                return pb::Response {
                    response: Some(pb::response::Response::SelectOption(
                        pb::SelectOptionResponse {
                            selected_index: choice as i32,
                        },
                    )),
                };
            }
        }
        _ => {}
    }

    choose_heuristic_response(state, my_who, req)
}

/// Map a live `pb::Action` from server to our unified RL index `0..ACTION_SPACE_SIZE`.
///
/// Preserves canonical skill slot layout: visible innate skills map to `3..3+n` (`0..4`) and
/// equipped Technique maps strictly to dedicated `IDX_TECHNIQUE` (`121`), preventing both
/// upstream's prepended Technique from shifting innate skills and any collision on 4-skill chars.
pub fn pb_action_to_rl_index(
    p_me: &pb::PlayerState,
    p_opp: &pb::PlayerState,
    action: &pb::Action,
) -> Option<usize> {
    match action.action.as_ref()? {
        pb::action::Action::SwitchActive(sw) => {
            let slot = p_me
                .character
                .iter()
                .position(|c| c.id == sw.character_id)?;
            (slot < 3).then_some(IDX_SWITCH_BASE + slot)
        }
        pb::action::Action::UseSkill(sk) => {
            let sid = sk.skill_definition_id as u32;
            let active_ch = p_me
                .active_character_id
                .and_then(|aid| p_me.character.iter().find(|c| c.id == aid))
                .or_else(|| p_me.character.first());
            if let Some(ch) = active_ch
                && let Some(cidx) = REGISTRY_V2.find_char(ch.definition_id as u32)
            {
                let cdef = &REGISTRY_V2.characters[cidx as usize];
                let mut visible_slot = 0usize;
                for &sidx in cdef.declared_skills {
                    let sdef = &REGISTRY_V2.skills[sidx as usize];
                    if sdef.trigger_on == TriggerOn::Initiative
                        && sdef.init_cfg.is_some_and(|ic| !ic.hidden)
                    {
                        if sdef.official_id == sid && visible_slot < 4 {
                            return Some(IDX_SKILL_BASE + visible_slot);
                        }
                        visible_slot += 1;
                    }
                }
                let matches_technique = ch.entity.iter().any(|e| {
                    REGISTRY_V2
                        .find_entity(e.definition_id as u32)
                        .is_some_and(|ei| {
                            let ts = REGISTRY_V2.entities[ei as usize].technique_skill;
                            ts != INVALID_SKILL
                                && REGISTRY_V2.skills[ts as usize].official_id == sid
                        })
                });
                if matches_technique {
                    return Some(IDX_TECHNIQUE);
                }
            }
            if let Some(sidx) = REGISTRY_V2.find_skill(sid, 0)
                && REGISTRY_V2.skills[sidx as usize].skill_kind == SkillKind::Technique
            {
                return Some(IDX_TECHNIQUE);
            }
            let mut innate_slot = 0usize;
            let mut found_slot = None;
            for s in &p_me.initiative_skill {
                let is_tech = REGISTRY_V2
                    .find_skill(s.definition_id as u32, 0)
                    .is_some_and(|sidx| {
                        REGISTRY_V2.skills[sidx as usize].skill_kind == SkillKind::Technique
                    });
                if is_tech {
                    continue;
                }
                if s.definition_id == sk.skill_definition_id {
                    found_slot = Some(innate_slot);
                    break;
                }
                innate_slot += 1;
            }
            let slot = found_slot?;
            (slot < 4).then_some(IDX_SKILL_BASE + slot)
        }
        pb::action::Action::PlayCard(pc) => {
            let hand_idx = p_me.hand_card.iter().position(|h| h.id == pc.card_id)?;
            if hand_idx >= 10 {
                return None;
            }
            let target_slot = if let Some(&tid) = pc.target_ids.first() {
                pb_target_slot(p_me, p_opp, tid)
            } else {
                0
            };
            Some(IDX_PLAY_BASE + hand_idx * PLAY_TARGETS_PER_CARD + target_slot)
        }
        pb::action::Action::ElementalTuning(et) => {
            let hand_idx = p_me
                .hand_card
                .iter()
                .position(|h| h.id == et.removed_card_id)?;
            (hand_idx < 10).then_some(IDX_TUNE_BASE + hand_idx)
        }
        pb::action::Action::DeclareEnd(_) => Some(IDX_DECLARE_END),
    }
}

/// Map a live target entity ID to its compact RL target slot (`1..=3` for characters,
/// `1..=4` for supports/summons, or `0` if unmatched).
#[inline]
pub(crate) fn pb_target_slot(p_me: &pb::PlayerState, p_opp: &pb::PlayerState, tid: i32) -> usize {
    if let Some(i) = p_me.character.iter().position(|c| c.id == tid) {
        return (i + 1).min(3);
    }
    if let Some(i) = p_opp.character.iter().position(|c| c.id == tid) {
        return (i + 1).min(3);
    }
    if let Some(i) = p_me.support.iter().position(|s| s.id == tid) {
        return (i + 1).min(4);
    }
    if let Some(i) = p_opp.summon.iter().position(|s| s.id == tid) {
        return (i + 1).min(4);
    }
    if let Some(i) = p_me.summon.iter().position(|s| s.id == tid) {
        return (i + 1).min(4);
    }
    if let Some(i) = p_opp.support.iter().position(|s| s.id == tid) {
        return (i + 1).min(4);
    }
    0
}

/// Fast built-in heuristic responder for any live server `pb::Request`.
/// Guarantees 100% legal responses (using server-provided `auto_selected_dice` and valid action lists).
pub fn choose_heuristic_response(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
) -> pb::Response {
    let me = my_who & 1;
    let p_me = state.player.get(me);

    let resp = match req.request.as_ref() {
        Some(pb::request::Request::ChooseActive(ca)) => {
            let chosen = ca.candidate_ids.first().copied().unwrap_or(0);
            pb::response::Response::ChooseActive(pb::ChooseActiveResponse {
                active_character_id: chosen,
            })
        }
        Some(pb::request::Request::SwitchHands(_)) => {
            let removed = p_me
                .map(|p| {
                    p.hand_card
                        .iter()
                        .filter(|c| {
                            let cost: i32 = c
                                .definition_cost
                                .iter()
                                .filter(|r| r.r#type <= 8)
                                .map(|r| r.count)
                                .sum();
                            cost >= 3
                        })
                        .map(|c| c.id)
                        .collect()
                })
                .unwrap_or_default();
            pb::response::Response::SwitchHands(pb::SwitchHandsResponse {
                removed_hand_ids: removed,
            })
        }
        Some(pb::request::Request::RerollDice(_)) => {
            let to_reroll = p_me
                .map(|p| {
                    let active_elem_proto = p
                        .active_character_id
                        .and_then(|aid| p.character.iter().find(|c| c.id == aid))
                        .and_then(|c| REGISTRY_V2.find_char(c.definition_id as u32))
                        .map(|i| {
                            tag_bit::element_from_tags(REGISTRY_V2.characters[i as usize].tags)
                                as i32
                        });
                    p.dice
                        .iter()
                        .copied()
                        .filter(|&d| d != pb::DiceType::Omni as i32 && Some(d) != active_elem_proto)
                        .collect()
                })
                .unwrap_or_default();
            pb::response::Response::RerollDice(pb::RerollDiceResponse {
                dice_to_reroll: to_reroll,
            })
        }
        Some(pb::request::Request::SelectCard(sc)) => {
            let id = sc.candidate_definition_ids.first().copied().unwrap_or(0);
            pb::response::Response::SelectCard(pb::SelectCardResponse {
                selected_definition_id: id,
            })
        }
        Some(pb::request::Request::SelectOption(_)) => {
            pb::response::Response::SelectOption(pb::SelectOptionResponse { selected_index: 0 })
        }
        Some(pb::request::Request::Action(act_req)) => {
            let mut best_idx = 0usize;
            let mut best_prio = -1i32;
            for (i, a) in act_req.action.iter().enumerate() {
                if a.validity != pb::ActionValidity::Valid as i32 {
                    continue;
                }
                let prio = match a.action.as_ref() {
                    Some(pb::action::Action::UseSkill(_)) => 100,
                    Some(pb::action::Action::PlayCard(_)) => 70,
                    Some(pb::action::Action::ElementalTuning(_)) => 40,
                    Some(pb::action::Action::SwitchActive(_)) => 30,
                    Some(pb::action::Action::DeclareEnd(_)) => 10,
                    None => 0,
                };
                if prio > best_prio {
                    best_prio = prio;
                    best_idx = i;
                }
            }
            let used_dice = act_req
                .action
                .get(best_idx)
                .map(|a| a.auto_selected_dice.clone())
                .unwrap_or_default();
            pb::response::Response::Action(pb::ActionResponse {
                chosen_action_index: best_idx as i32,
                used_dice,
            })
        }
        None => pb::response::Response::Action(pb::ActionResponse {
            chosen_action_index: 0,
            used_dice: vec![],
        }),
    };

    pb::Response {
        response: Some(resp),
    }
}
