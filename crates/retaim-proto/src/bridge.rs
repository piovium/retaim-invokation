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
use retaim_core::encoder::{
    ACTOR_OBS_DIM, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM, encode_card_semantics,
};
use retaim_core::rng::MinStdRng;
use retaim_core::state::{
    GameConfig, GameState, HandCard, HistoryEntry, MAX_HISTORY, PlayerState, StatusInst,
    SummonInst, SupportInst, WaitingFor, default_char, history_kind,
};
use retaim_core::types::{Aura, DiceType, INVALID_DEF, Phase};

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

/// Map an official ID into a compact token ID aligned with `FULL_REGISTRY` (`CORE_REGISTRY`).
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
    0
}

/// Encode live `pb::State` (from server SSE) into `retaim-core`'s Transformer observation format
/// without external history (convenience wrapper over `encode_pb_state_with_history`).
pub fn encode_pb_state(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    encode_pb_state_with_history(state, my_who, req, &[], actor_out, token_ids_out, mask_out);
}

/// Encode live `pb::State` plus recent observable action history (newest first) into
/// `retaim-core`'s exact 40-token Entity+History Transformer observation format.
pub fn encode_pb_state_with_history(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    history_newest_first: &[HistoryEntry],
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

    // Global features (aligned 1:1 with `retaim_core::encoder::encode_observation`)
    actor_out[0] = state.round_number as f32 / 15.0;
    actor_out[1] = state.phase as f32 / 5.0;
    if let Some(r) = req {
        match &r.request {
            Some(pb::request::Request::SwitchHands(_)) => actor_out[2] = 1.0,
            Some(pb::request::Request::ChooseActive(_)) => {
                if state.phase == pb::PhaseType::InitActives as i32 {
                    actor_out[3] = 1.0;
                } else {
                    actor_out[6] = 1.0; // DefeatedSwitch
                }
            }
            Some(pb::request::Request::RerollDice(_)) => actor_out[4] = 1.0,
            Some(pb::request::Request::Action(_)) => actor_out[5] = 1.0,
            _ => {}
        }
    }

    let mut my_dice = DicePool::empty();
    for &d in &p_me.dice {
        my_dice.add(DiceType::from_u8(d as u8), 1);
    }
    for (i, slot) in actor_out[7..15].iter_mut().enumerate() {
        *slot = my_dice.count_idx(i) as f32 / 8.0;
    }
    actor_out[15] = p_me.dice.len() as f32 / 16.0;
    actor_out[16] = p_opp.dice.len() as f32 / 16.0;
    actor_out[17] = p_me.hand_card.len() as f32 / 10.0;
    actor_out[18] = p_opp.hand_card.len() as f32 / 10.0;
    actor_out[19] = p_me.pile_card.len() as f32 / 30.0;
    actor_out[20] = p_opp.pile_card.len() as f32 / 30.0;
    actor_out[21] = if p_me.declared_end { 1.0 } else { 0.0 };
    actor_out[22] = if p_opp.declared_end { 1.0 } else { 0.0 };
    actor_out[23] = if p_me.dice.len().is_multiple_of(2) {
        1.0
    } else {
        0.0
    };
    actor_out[24] = if p_me.legend_used { 1.0 } else { 0.0 };
    actor_out[25] = if p_opp.legend_used { 1.0 } else { 0.0 };
    if p_me.declared_end && !p_opp.declared_end {
        actor_out[26] = 1.0;
    } else if p_opp.declared_end && !p_me.declared_end {
        actor_out[27] = 1.0;
    }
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
                let cid = ch.definition_id as u32;
                token_ids_out[tok] = official_to_token_id(cid, true, false);
                let elem_u8 = CORE_REGISTRY
                    .find_character_idx(cid)
                    .map_or(0, |i| CORE_REGISTRY.characters[i as usize].element as u8);
                let mut satiated = false;
                let mut has_weapon = false;
                let mut has_artifact = false;
                let mut has_talent = false;
                let mut status_cnt = 0usize;
                for ent in &ch.entity {
                    let did = ent.definition_id as u32;
                    if did == 101 {
                        satiated = true;
                    } else if let Some(c_idx) = CORE_REGISTRY.find_card_idx(did) {
                        match CORE_REGISTRY.cards[c_idx as usize].equipment_slot {
                            retaim_core::types::EquipmentSlot::Weapon => has_weapon = true,
                            retaim_core::types::EquipmentSlot::Artifact => has_artifact = true,
                            retaim_core::types::EquipmentSlot::Talent => has_talent = true,
                            retaim_core::types::EquipmentSlot::Technique => {}
                        }
                    } else {
                        status_cnt += 1;
                    }
                }
                actor_out[base] = 1.0;
                actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
                actor_out[base + 2] = if !ch.defeated { 1.0 } else { 0.0 };
                actor_out[base + 3] = if p.active_character_id == Some(ch.id) {
                    1.0
                } else {
                    0.0
                };
                actor_out[base + 4] = ch.health as f32 / 12.0;
                actor_out[base + 5] = ch.max_health as f32 / 12.0;
                actor_out[base + 6] = ch.energy as f32 / 3.0;
                actor_out[base + 7] = ch.max_energy as f32 / 3.0;
                actor_out[base + 8] = elem_u8 as f32 / 8.0;
                actor_out[base + 9] = Aura::from_proto(ch.aura).table_idx() as f32 / 6.0;
                actor_out[base + 10] = if satiated { 1.0 } else { 0.0 };
                actor_out[base + 11] = status_cnt as f32 / 8.0;
                actor_out[base + 12] = c as f32 / 2.0;
                actor_out[base + 13] = if has_weapon { 1.0 } else { 0.0 };
                actor_out[base + 14] = if has_artifact { 1.0 } else { 0.0 };
                actor_out[base + 15] = if has_talent { 1.0 } else { 0.0 };
            }
            tok += 1;
        }
    }

    for h in 0..10 {
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        if let Some(card) = p_me.hand_card.get(h) {
            let cid = card.definition_id as u32;
            token_ids_out[tok] = official_to_token_id(cid, false, false);
            let mut cost_delta: i32 = 0;
            for att in &card.attachment {
                let v = att.variable_value.unwrap_or(1);
                if att.definition_id == 202 {
                    cost_delta -= v;
                } else if att.definition_id == 201 {
                    cost_delta += v;
                }
            }
            let total_cost: i32 = card
                .definition_cost
                .iter()
                .filter(|r| r.r#type <= 8)
                .map(|r| r.count)
                .sum();
            actor_out[base] = 1.0;
            actor_out[base + 1] = total_cost as f32 / 5.0;
            actor_out[base + 6] = card.r#type as f32 / 6.0;
            actor_out[base + 7] = cost_delta as f32 / 3.0;
            actor_out[base + 8] = h as f32 / 10.0;
            if let Some(def_idx) = CORE_REGISTRY.find_card_idx(cid) {
                let cdef = &CORE_REGISTRY.cards[def_idx as usize];
                if card.r#type == 0 {
                    actor_out[base + 6] = (cdef.kind as u8) as f32 / 6.0;
                }
                actor_out[base + 2] = cdef.cost.aligned as f32 / 3.0;
                actor_out[base + 3] = cdef.cost.void as f32 / 3.0;
                actor_out[base + 4] = if cdef.is_fast { 1.0 } else { 0.0 };
                actor_out[base + 5] = if cdef.is_food { 1.0 } else { 0.0 };
                encode_card_semantics(cdef, &mut actor_out[base + 9..base + 16]);
            }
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
                let sid = sp.definition_id as u32;
                token_ids_out[tok] = official_to_token_id(sid, false, false);
                let usage_v = sp.variable_value.unwrap_or_else(|| {
                    CORE_REGISTRY
                        .find_card_idx(sid)
                        .map_or(1, |i| CORE_REGISTRY.cards[i as usize].initial_usage as i32)
                });
                actor_out[base] = 1.0;
                actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
                actor_out[base + 2] = if usage_v >= 255 {
                    1.0
                } else {
                    usage_v as f32 / 4.0
                };
            }
            tok += 1;
        }
    }

    // Recent observable action history tokens (tokens 32..40, newest first)
    for (age, entry) in history_newest_first.iter().take(MAX_HISTORY).enumerate() {
        let base = GLOBAL_FEAT_DIM + (tok + age) * TOKEN_FEAT_DIM;
        let is_me = entry.who == me as u8;
        token_ids_out[tok + age] = if entry.def_idx == INVALID_DEF {
            0
        } else {
            match entry.kind {
                history_kind::USE_SKILL => 1500 + (entry.def_idx as i32),
                history_kind::PLAY_CARD => 200 + (entry.def_idx as i32),
                history_kind::SWITCH_ACTIVE => 1 + (entry.def_idx as i32),
                history_kind::ELEMENTAL_TUNING if is_me => 200 + (entry.def_idx as i32),
                _ => 0,
            }
        };
        actor_out[base] = 1.0;
        actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
        actor_out[base + 2] = entry.kind as f32 / 5.0;
        actor_out[base + 3] = (MAX_HISTORY - age) as f32 * 0.125;
        actor_out[base + 4] = entry.round as f32 / 15.0;
        actor_out[base + 5] = entry.meta as f32 / 5.0;
        let kind_slot = (entry.kind as usize).saturating_sub(1);
        if kind_slot < 5 {
            actor_out[base + 6 + kind_slot] = 1.0;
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
                    if let Some(slot) = p_me.character.iter().position(|c| c.id == cid)
                        && slot < 3
                    {
                        mask_out[slot] = true;
                    }
                }
            }
            Some(pb::request::Request::SwitchHands(_)) => {
                mask_out[58..90].fill(true);
            }
            Some(pb::request::Request::RerollDice(_)) => {
                mask_out[90..104].fill(true);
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
            if chosen_rl_idx < 3
                && let Some(ch) = pm.character.get(chosen_rl_idx)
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
        (Some(pb::request::Request::RerollDice(_)), Some(pm))
            if (90..104).contains(&chosen_rl_idx) =>
        {
            let preset = (chosen_rl_idx - 90) as u8;
            let mut team_mask = 0u8;
            let mut active_bit = 0u8;
            let mut slot_bits = [0u8; 3];
            for (ci, ch) in pm.character.iter().take(3).enumerate() {
                if let Some(cidx) = CORE_REGISTRY.find_character_idx(ch.definition_id as u32) {
                    let elem = CORE_REGISTRY.characters[cidx as usize].element;
                    let bit = 1u8 << elem.idx();
                    slot_bits[ci] = bit;
                    if !ch.defeated {
                        team_mask |= bit;
                    }
                    if pm.active_character_id == Some(ch.id) {
                        active_bit = bit;
                    }
                }
            }
            let keep_mask: u8 = match preset {
                0 => 0x7F,
                1 => active_bit,
                2 => team_mask,
                3 => {
                    let mut counts = [0u8; 7];
                    for &d in &pm.dice {
                        if (1..=7).contains(&d) {
                            counts[(d - 1) as usize] += 1;
                        }
                    }
                    let mut m = team_mask;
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
            // Keep Omni dice and active character's element; reroll non-matching dice
            let to_reroll = p_me
                .map(|p| {
                    let active_elem_proto = p
                        .active_character_id
                        .and_then(|aid| p.character.iter().find(|c| c.id == aid))
                        .and_then(|c| CORE_REGISTRY.find_character_idx(c.definition_id as u32))
                        .map(|i| CORE_REGISTRY.characters[i as usize].element as i32);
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

/// Tracks observable action history across consecutive live `pb::State` updates from SSE.
#[derive(Default, Clone, Debug)]
pub struct LiveHistoryTracker {
    prev_state: Option<pb::State>,
    entries: Vec<HistoryEntry>, // newest at front (capped at MAX_HISTORY)
}

impl LiveHistoryTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn newest_first(&self) -> &[HistoryEntry] {
        &self.entries
    }

    fn push_entry(entries: &mut Vec<HistoryEntry>, entry: HistoryEntry) {
        entries.insert(0, entry);
        if entries.len() > MAX_HISTORY {
            entries.truncate(MAX_HISTORY);
        }
    }

    /// Diff `next` against previous `pb::State` to infer observable actions cleanly.
    pub fn observe(&mut self, next: &pb::State) {
        if next.player.len() < 2 {
            return;
        }
        if let Some(prev) = self.prev_state.as_ref()
            && prev.player.len() >= 2
        {
            let round = next.round_number.clamp(0, 15) as u8;
            for who in 0..2usize {
                let p0 = &prev.player[who];
                let p1 = &next.player[who];
                let opp0 = &prev.player[who ^ 1];
                let opp1 = &next.player[who ^ 1];
                let dice_spent = p0.dice.len().saturating_sub(p1.dice.len()).min(16) as u8;

                if !p0.declared_end && p1.declared_end {
                    Self::push_entry(
                        &mut self.entries,
                        HistoryEntry {
                            who: who as u8,
                            kind: history_kind::DECLARE_END,
                            round,
                            meta: 0,
                            def_idx: INVALID_DEF,
                        },
                    );
                } else if p0.active_character_id != p1.active_character_id
                    && let Some(aid) = p1.active_character_id
                {
                    let def_idx = p1
                        .character
                        .iter()
                        .find(|c| c.id == aid)
                        .and_then(|c| CORE_REGISTRY.find_character_idx(c.definition_id as u32))
                        .unwrap_or(INVALID_DEF);
                    Self::push_entry(
                        &mut self.entries,
                        HistoryEntry {
                            who: who as u8,
                            kind: history_kind::SWITCH_ACTIVE,
                            round,
                            meta: dice_spent,
                            def_idx,
                        },
                    );
                } else if p1.support.len() > p0.support.len() {
                    let def_idx = p1
                        .support
                        .last()
                        .and_then(|sp| CORE_REGISTRY.find_card_idx(sp.definition_id as u32))
                        .unwrap_or(INVALID_DEF);
                    Self::push_entry(
                        &mut self.entries,
                        HistoryEntry {
                            who: who as u8,
                            kind: history_kind::PLAY_CARD,
                            round,
                            meta: dice_spent,
                            def_idx,
                        },
                    );
                } else if p0.hand_card.len() > p1.hand_card.len() {
                    // Elemental tuning leaves dice count equal while transforming a die into active's element;
                    // playing a 0-cost card leaves both dice count AND dice contents unchanged.
                    let kind = if dice_spent == 0
                        && p0.dice.len() == p1.dice.len()
                        && p0.dice != p1.dice
                    {
                        history_kind::ELEMENTAL_TUNING
                    } else {
                        history_kind::PLAY_CARD
                    };
                    Self::push_entry(
                        &mut self.entries,
                        HistoryEntry {
                            who: who as u8,
                            kind,
                            round,
                            meta: dice_spent,
                            def_idx: INVALID_DEF,
                        },
                    );
                } else {
                    let opp_hp0: i32 = opp0.character.iter().map(|c| c.health).sum();
                    let opp_hp1: i32 = opp1.character.iter().map(|c| c.health).sum();
                    let energy_changed = p0
                        .character
                        .iter()
                        .zip(p1.character.iter())
                        .any(|(a, b)| a.energy != b.energy);
                    let summon_or_status_added = p1.summon.len() > p0.summon.len()
                        || p1.combat_status.len() > p0.combat_status.len();
                    if dice_spent > 0
                        && (opp_hp1 < opp_hp0 || energy_changed || summon_or_status_added)
                    {
                        Self::push_entry(
                            &mut self.entries,
                            HistoryEntry {
                                who: who as u8,
                                kind: history_kind::USE_SKILL,
                                round,
                                meta: dice_spent,
                                def_idx: INVALID_DEF,
                            },
                        );
                    }
                }
            }
        }
        self.prev_state = Some(next.clone());
    }
}

/// Reconstruct a best-effort `retaim_core::GameState` shadow copy from a live `pb::State` + `pb::Request`
/// so test-time Belief-PUCT search can run directly on `packages/server` matches.
pub fn reconstruct_shadow_game_state(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    tracker: &LiveHistoryTracker,
) -> Option<GameState> {
    if state.player.len() < 2 {
        return None;
    }
    let me = my_who & 1;
    let reg = CORE_REGISTRY;

    let mut players = [PlayerState::default(), PlayerState::default()];
    for (p_idx, pb_p) in state.player.iter().take(2).enumerate() {
        let mut ps = PlayerState::default();
        if pb_p.character.len() < 3 {
            return None;
        }
        for (c_idx, pb_ch) in pb_p.character.iter().take(3).enumerate() {
            let def_idx = reg.find_character_idx(pb_ch.definition_id as u32)?;
            let mut ch = default_char(
                def_idx,
                pb_ch.max_health.clamp(1, 50) as i8,
                pb_ch.max_energy.clamp(0, 10) as u8,
            );
            ch.hp = pb_ch.health.clamp(0, 50) as i8;
            ch.energy = pb_ch.energy.clamp(0, 10) as u8;
            ch.alive = !pb_ch.defeated && ch.hp > 0;
            ch.aura = Aura::from_proto(pb_ch.aura);
            for ent in &pb_ch.entity {
                let did = ent.definition_id as u32;
                if did == 101 {
                    ch.satiated = true;
                } else if let Some(c_def) = reg.find_card_idx(did) {
                    let cd = &reg.cards[c_def as usize];
                    match cd.equipment_slot {
                        retaim_core::types::EquipmentSlot::Weapon => ch.weapon_idx = c_def,
                        retaim_core::types::EquipmentSlot::Artifact => ch.artifact_idx = c_def,
                        retaim_core::types::EquipmentSlot::Talent => ch.talent_idx = c_def,
                        retaim_core::types::EquipmentSlot::Technique => {
                            ch.technique_idx = c_def;
                            ch.technique_usage =
                                ent.variable_value
                                    .unwrap_or(cd.initial_usage.max(2) as i32)
                                    .clamp(0, 20) as u8;
                        }
                    }
                } else if let Some(st_idx) = reg.find_status_idx(did) {
                    let sdef = &reg.statuses[st_idx as usize];
                    ch.statuses.push(StatusInst {
                        def_idx: st_idx,
                        usage: ent
                            .variable_value
                            .unwrap_or(sdef.initial_usage as i32)
                            .clamp(0, 20) as u8,
                        round_used: 0,
                        duration: sdef.duration,
                        counter: 0,
                    });
                }
            }
            if pb_p.active_character_id == Some(pb_ch.id) {
                ps.active_idx = c_idx as u8;
            }
            ps.characters[c_idx] = ch;
        }

        let mut pool = DicePool::empty();
        for &d in &pb_p.dice {
            pool.add(DiceType::from_u8(d as u8), 1);
        }
        ps.dice = pool;
        ps.declared_end = pb_p.declared_end;
        ps.legend_used = pb_p.legend_used;
        ps.can_charged = ps.dice.total().is_multiple_of(2);

        // Hands: known for `me`, generic competitive staple placeholder for opponent's hidden cards
        let fallback_card = reg.find_card_idx(332004).unwrap_or(0);
        for hc in pb_p.hand_card.iter().take(retaim_core::state::MAX_HANDS) {
            let cid = if p_idx == me {
                reg.find_card_idx(hc.definition_id as u32)
                    .unwrap_or(fallback_card)
            } else {
                fallback_card
            };
            ps.hands.push(HandCard {
                def_idx: cid,
                cost_delta: 0,
                conductive: 0,
            });
        }
        for _ in 0..pb_p.pile_card.len().min(retaim_core::state::MAX_PILE) {
            ps.pile
                .push(retaim_core::state::PileCard::initial(fallback_card));
        }

        for sm in pb_p.summon.iter().take(retaim_core::state::MAX_SUMMONS) {
            if let Some(sidx) = reg.find_summon_idx(sm.definition_id as u32) {
                let sdef = &reg.summons[sidx as usize];
                ps.summons.push(SummonInst {
                    def_idx: sidx,
                    usage: sm
                        .variable_value
                        .unwrap_or(sdef.initial_usage as i32)
                        .clamp(1, 20) as u8,
                    round_used: 0,
                });
            }
        }
        for sp in pb_p.support.iter().take(retaim_core::state::MAX_SUPPORTS) {
            if let Some(cidx) = reg.find_card_idx(sp.definition_id as u32) {
                let cdef = &reg.cards[cidx as usize];
                ps.supports.push(SupportInst {
                    def_idx: cidx,
                    usage: sp
                        .variable_value
                        .unwrap_or(cdef.initial_usage as i32)
                        .clamp(0, 255) as u8,
                    round_used: 0,
                    counter: 0,
                });
            }
        }
        for cs in pb_p
            .combat_status
            .iter()
            .take(retaim_core::state::MAX_COMBAT_STATUSES)
        {
            if let Some(st_idx) = reg.find_status_idx(cs.definition_id as u32) {
                let sdef = &reg.statuses[st_idx as usize];
                ps.combat_statuses.push(StatusInst {
                    def_idx: st_idx,
                    usage: cs
                        .variable_value
                        .unwrap_or(sdef.initial_usage as i32)
                        .clamp(1, 20) as u8,
                    round_used: 0,
                    duration: sdef.duration,
                    counter: 0,
                });
            }
        }
        // Ensure active_idx points to an alive character when server snapshot omits or lags active_character_id
        if !ps.characters[ps.active_idx as usize].is_alive()
            && let Some(first_alive) = ps.characters.iter().position(|c| c.is_alive())
        {
            ps.active_idx = first_alive as u8;
        }
        // Populate exact listen_mask and special_flags so live Belief-PUCT matches core rules & speed
        retaim_core::engine::recompute_player_masks(reg, &mut ps);
        players[p_idx] = ps;
    }

    let waiting = match req.request.as_ref()? {
        pb::request::Request::SwitchHands(_) => WaitingFor::InitHands { who: me as u8 },
        pb::request::Request::ChooseActive(_) => {
            if state.phase == pb::PhaseType::InitActives as i32 {
                WaitingFor::InitActive { who: me as u8 }
            } else {
                WaitingFor::DefeatedSwitch {
                    who: me as u8,
                    next_turn_after: me as u8,
                }
            }
        }
        pb::request::Request::RerollDice(_) => WaitingFor::Reroll {
            who: me as u8,
            remaining: 1,
        },
        pb::request::Request::Action(_) => WaitingFor::Action { who: me as u8 },
        pb::request::Request::SelectCard(_) | pb::request::Request::SelectOption(_) => return None,
    };

    let phase = match state.phase {
        0 => Phase::InitHands,
        1 => Phase::InitActives,
        2 => Phase::Roll,
        3 => Phase::Action,
        4 => Phase::End,
        _ => Phase::GameEnd,
    };

    let mut gs = GameState {
        config: GameConfig::default(),
        rng: MinStdRng::new((state.round_number.max(1) as u32) * 997 + (me as u32) + 1),
        phase,
        round: state.round_number.clamp(0, 15) as u8,
        current_turn: me as u8,
        first_end_player: if players[0].declared_end {
            0
        } else if players[1].declared_end {
            1
        } else {
            255
        },
        winner: 255,
        waiting,
        pending_post_skill: None,
        phase_reaction_mask: 0,
        skip_next_turn_mask: 0,
        end_phase_order_idx: 0,
        end_phase_summon_idx: 0,
        end_phase_summon_limit: 0,
        end_phase_cond_mask: [0; 2],
        players,
        history: [HistoryEntry::default(); MAX_HISTORY],
        history_head: 0,
        history_len: 0,
        step_count: 0,
    };
    for entry in tracker.newest_first().iter().rev() {
        let saved_round = gs.round;
        gs.round = entry.round;
        gs.push_history(entry.who, entry.kind, entry.meta, entry.def_idx);
        gs.round = saved_round;
    }
    Some(gs)
}
