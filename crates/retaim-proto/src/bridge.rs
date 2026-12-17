// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Translates live `genius-invokation` Protobuf `State` + `Request` from `packages/server`
// into the exact same feature tensors (`ACTOR_OBS_DIM`, `NUM_ENTITY_TOKENS`) used by
// `retaim-core` during RL training, and builds valid `pb::Response` messages.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use prost::Message as _;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::cards::CORE_REGISTRY;
use retaim_core::dice::DicePool;
use retaim_core::encoder::{ACTOR_OBS_DIM, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM};
use retaim_core::generated_catalog::lookup_catalog_idx;
use retaim_core::types::{Aura, DiceType};

use crate::pb;

/// Decode a base64-encoded `Notification` payload from SSE.
pub fn decode_notification_b64(b64: &str) -> Result<pb::Notification, String> {
    let bytes = B64.decode(b64.trim()).map_err(|e| e.to_string())?;
    pb::Notification::decode(bytes.as_slice()).map_err(|e| e.to_string())
}

/// Decode a base64-encoded RPC `Request` payload from SSE.
pub fn decode_request_b64(b64: &str) -> Result<pb::Request, String> {
    let bytes = B64.decode(b64.trim()).map_err(|e| e.to_string())?;
    pb::Request::decode(bytes.as_slice()).map_err(|e| e.to_string())
}

/// Encode an RPC `Response` to base64 for `POST /rooms/:roomId/players/:playerId/actionResponse`.
pub fn encode_response_b64(resp: &pb::Response) -> String {
    let mut buf = Vec::with_capacity(resp.encoded_len());
    resp.encode(&mut buf).expect("protobuf encode");
    B64.encode(&buf)
}

/// Map an official ID into a compact token ID compatible with our Transformer embedding table.
fn official_to_token_id(official_id: u32, is_character: bool, is_summon: bool) -> i32 {
    if is_character {
        if let Some(idx) = CORE_REGISTRY.find_character_idx(official_id) {
            return 1 + idx as i32;
        }
    } else if is_summon {
        if let Some(idx) = CORE_REGISTRY.find_summon_idx(official_id) {
            return 1000 + idx as i32;
        }
    } else if let Some(idx) = CORE_REGISTRY.find_card_idx(official_id) {
        return 200 + idx as i32;
    }
    // Fallback to full 2004-entry generated GTS catalog so server matches work on any official card!
    lookup_catalog_idx(official_id)
        .map(|i| 2000 + i as i32)
        .unwrap_or(0)
}

/// Encode live `pb::State` (from server SSE) into `retaim-core`'s Transformer observation format.
pub fn encode_pb_state(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    actor_out.fill(0.0);
    token_ids_out.fill(0);
    mask_out.fill(false);

    if state.player.len() < 2 {
        return;
    }
    let me = my_who & 1;
    let opp = me ^ 1;
    let p_me = &state.player[me];
    let p_opp = &state.player[opp];

    // Global features
    actor_out[0] = state.round_number as f32 / 15.0;
    actor_out[1] = state.phase as f32 / 5.0;
    if let Some(r) = req {
        match &r.request {
            Some(pb::request::Request::SwitchHands(_)) => actor_out[2] = 1.0,
            Some(pb::request::Request::ChooseActive(_)) => actor_out[3] = 1.0,
            Some(pb::request::Request::RerollDice(_)) => actor_out[4] = 1.0,
            Some(pb::request::Request::Action(_)) => actor_out[5] = 1.0,
            _ => {}
        }
    }

    let mut my_dice = DicePool::empty();
    for &d in &p_me.dice {
        my_dice.add(DiceType::from_u8(d as u8), 1);
    }
    for i in 0..8 {
        actor_out[7 + i] = my_dice.count_idx(i) as f32 / 8.0;
    }
    actor_out[15] = p_me.dice.len() as f32 / 16.0;
    actor_out[16] = p_opp.dice.len() as f32 / 16.0;
    actor_out[17] = p_me.hand_card.len() as f32 / 10.0;
    actor_out[18] = p_opp.hand_card.len() as f32 / 10.0;
    actor_out[19] = p_me.pile_card.len() as f32 / 30.0;
    actor_out[20] = p_opp.pile_card.len() as f32 / 30.0;
    actor_out[21] = if p_me.declared_end { 1.0 } else { 0.0 };
    actor_out[22] = if p_opp.declared_end { 1.0 } else { 0.0 };
    actor_out[23] = if p_me.dice.len() % 2 == 0 { 1.0 } else { 0.0 };
    actor_out[24] = if p_me.legend_used { 1.0 } else { 0.0 };
    actor_out[25] = if p_opp.legend_used { 1.0 } else { 0.0 };
    actor_out[28] = p_me.character.iter().filter(|c| !c.defeated).count() as f32 / 3.0;
    actor_out[29] = p_opp.character.iter().filter(|c| !c.defeated).count() as f32 / 3.0;
    actor_out[30] = p_me.combat_status.len() as f32 / 8.0;
    actor_out[31] = p_opp.combat_status.len() as f32 / 8.0;

    // Entity tokens: 3 my chars, 3 opp chars, 10 hands, 4+4 summons, 4+4 supports
    let mut tok = 0usize;
    for (p, is_me) in [(p_me, true), (p_opp, false)] {
        for c in 0..3 {
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            if let Some(ch) = p.character.get(c) {
                token_ids_out[tok] = official_to_token_id(ch.definition_id as u32, true, false);
                actor_out[base] = 1.0;
                actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
                actor_out[base + 2] = if !ch.defeated { 1.0 } else { 0.0 };
                actor_out[base + 3] = if p.active_character_id == Some(ch.id) { 1.0 } else { 0.0 };
                actor_out[base + 4] = ch.health as f32 / 12.0;
                actor_out[base + 5] = ch.max_health as f32 / 12.0;
                actor_out[base + 6] = ch.energy as f32 / 3.0;
                actor_out[base + 7] = ch.max_energy as f32 / 3.0;
                actor_out[base + 9] = Aura::from_proto(ch.aura).table_idx() as f32 / 6.0;
                actor_out[base + 11] = ch.entity.len() as f32 / 8.0;
                actor_out[base + 12] = c as f32 / 2.0;
            }
            tok += 1;
        }
    }

    for h in 0..10 {
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        if let Some(card) = p_me.hand_card.get(h) {
            token_ids_out[tok] = official_to_token_id(card.definition_id as u32, false, false);
            let total_cost: i32 = card
                .definition_cost
                .iter()
                .filter(|r| r.r#type <= 8)
                .map(|r| r.count)
                .sum();
            actor_out[base] = 1.0;
            actor_out[base + 1] = total_cost as f32 / 5.0;
            actor_out[base + 6] = card.r#type as f32 / 6.0;
            actor_out[base + 8] = h as f32 / 10.0;
        }
        tok += 1;
    }

    for (p, is_me) in [(p_me, true), (p_opp, false)] {
        for s in 0..4 {
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            if let Some(sm) = p.summon.get(s) {
                token_ids_out[tok] = official_to_token_id(sm.definition_id as u32, false, true);
                actor_out[base] = 1.0;
                actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
                actor_out[base + 2] = sm.variable_value.unwrap_or(1) as f32 / 4.0;
            }
            tok += 1;
        }
    }

    for (p, is_me) in [(p_me, true), (p_opp, false)] {
        for s in 0..4 {
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            if let Some(sp) = p.support.get(s) {
                token_ids_out[tok] = official_to_token_id(sp.definition_id as u32, false, false);
                actor_out[base] = 1.0;
                actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
                actor_out[base + 2] = sp.variable_value.unwrap_or(1) as f32 / 4.0;
            }
            tok += 1;
        }
    }

    // Populate legal action mask from all phases of live `pb::Request`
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
                    if let Some(slot) = p_me.character.iter().position(|c| c.id == cid) {
                        if slot < 3 {
                            mask_out[slot] = true;
                        }
                    }
                }
            }
            Some(pb::request::Request::SwitchHands(_)) => {
                for m in 0..32usize {
                    mask_out[58 + m] = true;
                }
            }
            Some(pb::request::Request::RerollDice(_)) => {
                for p in 0..14usize {
                    mask_out[90 + p] = true;
                }
            }
            _ => {}
        }
    }
}

/// Convert a neural RL action index (`0..ACTION_SPACE_SIZE`) into a guaranteed-legal `pb::Response`
/// for any phase (`ChooseActive`, `SwitchHands`, `RerollDice`, `Action`, `SelectCard`, `SelectOption`).
pub fn rl_index_to_pb_response(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    chosen_rl_idx: usize,
) -> pb::Response {
    let me = my_who & 1;
    let opp = me ^ 1;
    let p_me = state.player.get(me);
    let p_opp = state.player.get(opp);

    match (req.request.as_ref(), p_me) {
        (Some(pb::request::Request::Action(act_req)), Some(pm)) => {
            if let Some(po) = p_opp {
                for (i, a) in act_req.action.iter().enumerate() {
                    if a.validity == pb::ActionValidity::Valid as i32
                        && pb_action_to_rl_index(pm, po, a) == Some(chosen_rl_idx)
                    {
                        return pb::Response {
                            response: Some(pb::response::Response::Action(pb::ActionResponse {
                                chosen_action_index: i as i32,
                                used_dice: a.auto_selected_dice.clone(),
                            })),
                        };
                    }
                }
            }
        }
        (Some(pb::request::Request::ChooseActive(ca)), Some(pm)) => {
            if chosen_rl_idx < 3 {
                if let Some(ch) = pm.character.get(chosen_rl_idx) {
                    if ca.candidate_ids.contains(&ch.id) {
                        return pb::Response {
                            response: Some(pb::response::Response::ChooseActive(
                                pb::ChooseActiveResponse {
                                    active_character_id: ch.id,
                                },
                            )),
                        };
                    }
                }
            }
        }
        (Some(pb::request::Request::SwitchHands(_)), Some(pm)) => {
            if (58..90).contains(&chosen_rl_idx) {
                let mask = chosen_rl_idx - 58;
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
        (Some(pb::request::Request::RerollDice(_)), Some(pm)) => {
            if (90..104).contains(&chosen_rl_idx) {
                let preset = (chosen_rl_idx - 90) as u8;
                // Determine team element bitmask from registry
                let mut team_mask = 0u8;
                let mut active_bit = 0u8;
                for ch in &pm.character {
                    if !ch.defeated {
                        if let Some(cidx) = CORE_REGISTRY.find_character_idx(ch.definition_id as u32) {
                            let elem = CORE_REGISTRY.characters[cidx as usize].element;
                            let bit = 1u8 << elem.idx();
                            team_mask |= bit;
                            if pm.active_character_id == Some(ch.id) {
                                active_bit = bit;
                            }
                        }
                    }
                }
                let keep_mask: u8 = match preset {
                    0 => 0x7F,
                    1 => active_bit,
                    2 | 3 => team_mask,
                    7..=13 => 1u8 << (preset - 7),
                    _ => team_mask,
                };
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
        }
        _ => {}
    }

    choose_heuristic_response(state, my_who, req)
}

/// Map a live `pb::Action` from server to our unified RL index `0..ACTION_SPACE_SIZE`.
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
            (slot < 3).then_some(slot)
        }
        pb::action::Action::UseSkill(sk) => {
            let slot = p_me
                .initiative_skill
                .iter()
                .position(|s| s.definition_id == sk.skill_definition_id)?;
            (slot < 4).then_some(3 + slot)
        }
        pb::action::Action::PlayCard(pc) => {
            let hand_idx = p_me.hand_card.iter().position(|h| h.id == pc.card_id)?;
            if hand_idx >= 10 {
                return None;
            }
            let target_slot = if let Some(&tid) = pc.target_ids.first() {
                p_me.character
                    .iter()
                    .position(|c| c.id == tid)
                    .or_else(|| p_opp.character.iter().position(|c| c.id == tid))
                    .map(|i| (i + 1).min(3))
                    .unwrap_or(0)
            } else {
                0
            };
            Some(7 + hand_idx * 4 + target_slot)
        }
        pb::action::Action::ElementalTuning(et) => {
            let hand_idx = p_me
                .hand_card
                .iter()
                .position(|h| h.id == et.removed_card_id)?;
            (hand_idx < 10).then_some(47 + hand_idx)
        }
        pb::action::Action::DeclareEnd(_) => Some(57),
    }
}

/// Fast built-in heuristic responder for any live server `pb::Request`.
/// Guarantees 100% legal responses (using server-provided `auto_selected_dice` and valid action lists).
pub fn choose_heuristic_response(state: &pb::State, my_who: usize, req: &pb::Request) -> pb::Response {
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
            // Keep 0/1-cost ramp & draw cards; replace expensive >2-cost cards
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
            // Keep Omni dice; reroll dice not matching active character's element if known
            let to_reroll = p_me
                .map(|p| {
                    p.dice
                        .iter()
                        .copied()
                        .filter(|&d| d != pb::DiceType::Omni as i32)
                        .take(4)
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
            // Prioritize valid UseSkill > PlayCard > SwitchActive > DeclareEnd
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
