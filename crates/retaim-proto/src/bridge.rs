// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-skew single-encoder Protobuf bridge translating live `genius-invokation` `pb::Notification`,
// `pb::State`, and `pb::Request` into `retaim-core`'s exact `v2::GameV2` / `v2::GameStateV2` and
// delegating directly to `retaim_core::encoder::encode_actor_features` (0.0 ULP train-serve parity).

use std::collections::HashMap;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use prost::Message as _;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{
    ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_MULLIGAN_BASE, IDX_PLAY_BASE, IDX_REROLL_BASE,
    IDX_SELECT_BASE, IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE,
};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, encode_actor_features,
};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::generated::meta::VAR_USAGEPERROUND;
use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
use retaim_core::v2::rl::{HistoryEntry, MAX_HISTORY, history_kind, reroll_preset_to_keep_mask_v2};
use retaim_core::v2::state::{
    AttachmentInst, CardInst, CharEntityInst, CharInst, CombatStatusInst, DicePoolV2,
    ExtensionsState, GameConfigV2, GameStateV2, MAX_ATTACHMENTS_PER_PLAYER, MAX_CHAR_ENTITIES,
    MAX_COMBAT_STATUSES, MAX_HANDS, MAX_PILE, MAX_SUMMONS, MAX_SUPPORTS, PlayerStateV2, RngV2,
    SummonInst, SupportInst, WaitingV2,
};
use retaim_core::v2::types::{
    AuraKind, DefIdx, DiceKind, EntryStatusKind, INVALID_DEF, INVALID_SKILL, PhaseKind,
    PlungingKind, TriggerOn, Uid, common_id, tag_bit,
};

use crate::client::DeckPayload;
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
                mask_out[IDX_REROLL_BASE..IDX_REROLL_BASE + 14].fill(true);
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

/// Encode live `pb::State` without external tracker (convenience wrapper over `encode_pb_state_with_tracker`).
pub fn encode_pb_state(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let tracker = LiveHistoryTracker::new();
    encode_pb_state_with_tracker(
        state,
        my_who,
        req,
        &tracker,
        None,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        mask_out,
    );
}

/// Encode live `pb::State` plus explicit newest-first `HistoryEntry` slice directly via
/// `retaim_core::encoder::encode_actor_features` (0.0 ULP bit-exact train-serve parity).
#[allow(clippy::too_many_arguments)]
pub fn encode_pb_state_with_history(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    history_newest_first: &[HistoryEntry],
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let mut tracker = LiveHistoryTracker::new();
    tracker.entries = history_newest_first
        .iter()
        .take(MAX_HISTORY)
        .copied()
        .collect();
    encode_pb_state_with_tracker(
        state,
        my_who,
        req,
        &tracker,
        None,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        mask_out,
    );
}

/// Single-encoder zero-skew observation builder: reconstructs the tracked shadow `GameV2` and
/// delegates directly to `retaim_core::encoder::encode_actor_features` (zero duplicated float math!).
#[allow(clippy::too_many_arguments)]
pub fn encode_pb_state_with_tracker(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    tracker: &LiveHistoryTracker,
    own_deck: Option<&DeckPayload>,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let bits = fill_mask_from_pb_request(state, my_who, req, mask_out);
    let Some(shadow) = reconstruct_shadow_game_inner(state, my_who, req, tracker, own_deck, true)
    else {
        actor_out.fill(0.0);
        token_ids_out.fill(0);
        char_equip_ids_out.fill(0);
        return;
    };
    encode_actor_features(
        &REGISTRY_V2,
        &shadow.state,
        tracker.newest_first(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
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
            if (IDX_REROLL_BASE..IDX_REROLL_BASE + 14).contains(&chosen_rl_idx) =>
        {
            let preset = (chosen_rl_idx - IDX_REROLL_BASE) as u8;
            let tracker = LiveHistoryTracker::new();
            let keep_mask = if let Some(shadow) =
                reconstruct_shadow_game_inner(state, my_who, Some(req), &tracker, None, true)
            {
                reroll_preset_to_keep_mask_v2(&REGISTRY_V2, &shadow.state, me as u8, preset)
            } else {
                0x7F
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
/// equipped Technique maps strictly to dedicated `IDX_TECHNIQUE` (`109`), preventing both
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
                && REGISTRY_V2.skills[sidx as usize].skill_kind
                    == retaim_core::v2::types::SkillKind::Technique
            {
                return Some(IDX_TECHNIQUE);
            }
            let slot = p_me
                .initiative_skill
                .iter()
                .position(|s| s.definition_id == sk.skill_definition_id)?;
            (slot < 4).then_some(IDX_SKILL_BASE + slot)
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
                    .or_else(|| p_me.support.iter().position(|s| s.id == tid))
                    .or_else(|| p_opp.summon.iter().position(|s| s.id == tid))
                    .or_else(|| p_me.summon.iter().position(|s| s.id == tid))
                    .or_else(|| p_opp.support.iter().position(|s| s.id == tid))
                    .map(|i| (i + 1).min(3))
                    .unwrap_or(0)
            } else {
                0
            };
            Some(IDX_PLAY_BASE + hand_idx * 4 + target_slot)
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

pub type LiveMatchTracker = LiveHistoryTracker;

/// Tracks exact observable action history and non-snapshotted match state (`first_end_player`,
/// `plunging`, `has_defeated`, and spent own deck cards) from live SSE `pb::Notification`s.
#[derive(Clone, Debug)]
pub struct LiveHistoryTracker {
    prev_state: Option<pb::State>,
    entries: Vec<HistoryEntry>, // newest at front (capped at MAX_HISTORY)
    first_end_player: u8,
    plunging: [PlungingKind; 2],
    has_defeated_this_round: [bool; 2],
    my_spent_cards: Vec<u32>,
    last_round: i32,
}

impl Default for LiveHistoryTracker {
    fn default() -> Self {
        Self {
            prev_state: None,
            entries: Vec::new(),
            first_end_player: 255,
            plunging: [PlungingKind::None; 2],
            has_defeated_this_round: [false; 2],
            my_spent_cards: Vec::new(),
            last_round: 0,
        }
    }
}

impl LiveHistoryTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn newest_first(&self) -> &[HistoryEntry] {
        &self.entries
    }

    pub fn first_end_player(&self) -> u8 {
        self.first_end_player
    }

    pub fn plunging(&self, who: usize) -> PlungingKind {
        self.plunging[who & 1]
    }

    pub fn has_defeated_this_round(&self, who: usize) -> bool {
        self.has_defeated_this_round[who & 1]
    }

    fn push_entry(&mut self, entry: HistoryEntry) {
        self.entries.insert(0, entry);
        if self.entries.len() > MAX_HISTORY {
            self.entries.truncate(MAX_HISTORY);
        }
    }

    /// Consume a full `pb::Notification` (state + `repeated ExposedMutation`) with `HandleEventEM`
    /// nesting guard for exact action history, `first_end_player`, `plunging`, and spent-card tracking.
    pub fn observe_notification(&mut self, notif: &pb::Notification, my_who: usize) {
        let me = my_who & 1;
        if notif.mutation.is_empty() {
            if let Some(st) = notif.state.as_ref() {
                self.observe(st);
            }
            return;
        }

        let mut handle_event_depth: usize = 0;
        let mut last_dice_spent = [0u8; 2];

        for em in &notif.mutation {
            let Some(m) = em.mutation.as_ref() else {
                continue;
            };
            match m {
                pb::exposed_mutation::Mutation::HandleEvent(he) => {
                    if he.is_close {
                        handle_event_depth = handle_event_depth.saturating_sub(1);
                    } else {
                        handle_event_depth = handle_event_depth.saturating_add(1);
                    }
                }
                pb::exposed_mutation::Mutation::StepRound(_) => {
                    self.first_end_player = 255;
                    self.plunging = [PlungingKind::None; 2];
                    self.has_defeated_this_round = [false; 2];
                }
                pb::exposed_mutation::Mutation::ResetDice(rd) => {
                    let w = (rd.who as usize) & 1;
                    if rd.reason == pb::ResetDiceReason::Consume as i32
                        && let Some(prev) = self.prev_state.as_ref()
                        && let Some(p_prev) = prev.player.get(w)
                    {
                        last_dice_spent[w] =
                            p_prev.dice.len().saturating_sub(rd.dice.len()).min(16) as u8;
                    }
                }
                pb::exposed_mutation::Mutation::SkillUsed(sk) => {
                    let w = (sk.who as usize) & 1;
                    let is_active_cast = sk.triggered_on.is_none()
                        && matches!(
                            sk.skill_type,
                            x if x == pb::SkillType::Normal as i32
                                || x == pb::SkillType::Elemental as i32
                                || x == pb::SkillType::Burst as i32
                                || x == pb::SkillType::Technique as i32
                        );
                    if is_active_cast {
                        let sid = sk.skill_definition_id as u32;
                        let def_idx = REGISTRY_V2.find_skill(sid, 0).unwrap_or(INVALID_DEF);
                        let is_tech = sk.skill_type == pb::SkillType::Technique as i32;
                        if !is_tech {
                            self.plunging[w] = PlungingKind::None;
                        }
                        let param = if is_tech {
                            4u8
                        } else {
                            notif
                                .state
                                .as_ref()
                                .or(self.prev_state.as_ref())
                                .and_then(|st| st.player.get(w))
                                .and_then(|p| {
                                    p.active_character_id
                                        .and_then(|aid| p.character.iter().find(|c| c.id == aid))
                                })
                                .and_then(|ch| REGISTRY_V2.find_char(ch.definition_id as u32))
                                .and_then(|cidx| {
                                    let mut vs = 0u8;
                                    for &sidx in
                                        REGISTRY_V2.characters[cidx as usize].declared_skills
                                    {
                                        let sdef = &REGISTRY_V2.skills[sidx as usize];
                                        if sdef.trigger_on == TriggerOn::Initiative
                                            && sdef.init_cfg.is_some_and(|ic| !ic.hidden)
                                        {
                                            if sdef.official_id == sid {
                                                return Some(vs);
                                            }
                                            vs += 1;
                                        }
                                    }
                                    None
                                })
                                .unwrap_or(0)
                        };
                        self.push_entry(HistoryEntry {
                            kind: history_kind::USE_SKILL,
                            actor: w as u8,
                            def_idx,
                            param,
                            dice_spent: last_dice_spent[w],
                        });
                        last_dice_spent[w] = 0;
                    }
                }
                pb::exposed_mutation::Mutation::SwitchActive(sw) => {
                    let w = (sw.who as usize) & 1;
                    self.plunging[w] = PlungingKind::Eligible;
                    if sw.from_action != pb::SwitchActiveFromAction::None as i32 {
                        let def_idx = REGISTRY_V2
                            .find_char(sw.character_definition_id as u32)
                            .unwrap_or(INVALID_DEF);
                        let param = notif
                            .state
                            .as_ref()
                            .or(self.prev_state.as_ref())
                            .and_then(|st| st.player.get(w))
                            .and_then(|p| {
                                p.character
                                    .iter()
                                    .position(|c| c.definition_id == sw.character_definition_id)
                            })
                            .unwrap_or(0) as u8;
                        self.push_entry(HistoryEntry {
                            kind: history_kind::SWITCH_ACTIVE,
                            actor: w as u8,
                            def_idx,
                            param,
                            dice_spent: last_dice_spent[w],
                        });
                        last_dice_spent[w] = 0;
                    }
                }
                pb::exposed_mutation::Mutation::ChooseActiveDone(ca) => {
                    let w = (ca.who as usize) & 1;
                    self.plunging[w] = PlungingKind::Eligible;
                }
                pb::exposed_mutation::Mutation::RemoveEntity(rem) => {
                    let w = (rem.who as usize) & 1;
                    let did = rem.entity.as_ref().map_or(0, |e| e.definition_id as u32);
                    if rem.reason == pb::RemoveEntityReason::ElementalTuning as i32 {
                        let def_idx = if w == me {
                            if did != 0 {
                                self.my_spent_cards.push(did);
                            }
                            REGISTRY_V2.find_entity(did).unwrap_or(INVALID_DEF)
                        } else {
                            INVALID_DEF
                        };
                        self.push_entry(HistoryEntry {
                            kind: history_kind::ELEMENTAL_TUNING,
                            actor: w as u8,
                            def_idx,
                            param: 0,
                            dice_spent: 1,
                        });
                    } else if handle_event_depth == 0
                        && matches!(
                            rem.reason,
                            x if x == pb::RemoveEntityReason::EventCardPlayed as i32
                                || x == pb::RemoveEntityReason::EventCardPlayNoEffect as i32
                                || x == pb::RemoveEntityReason::EquipOverridden as i32
                        )
                    {
                        if w == me && did != 0 {
                            self.my_spent_cards.push(did);
                        }
                        let def_idx = REGISTRY_V2.find_entity(did).unwrap_or(INVALID_DEF);
                        self.push_entry(HistoryEntry {
                            kind: history_kind::PLAY_CARD,
                            actor: w as u8,
                            def_idx,
                            param: 0,
                            dice_spent: last_dice_spent[w],
                        });
                        last_dice_spent[w] = 0;
                    } else if w == me
                        && did != 0
                        && matches!(
                            rem.r#where,
                            x if x == pb::EntityArea::Hand as i32
                                || x == pb::EntityArea::Support as i32
                                || x == pb::EntityArea::Character as i32
                        )
                        && (rem.r#where != pb::EntityArea::Hand as i32
                            || matches!(
                                rem.reason,
                                x if x == pb::RemoveEntityReason::Discarded as i32
                                    || x == pb::RemoveEntityReason::Overflow as i32
                                    || x == pb::RemoveEntityReason::EventCardDrawn as i32
                            ))
                    {
                        self.my_spent_cards.push(did);
                    }
                }
                pb::exposed_mutation::Mutation::MoveEntity(mv) => {
                    let from_w = (mv.from_who as usize) & 1;
                    if handle_event_depth == 0
                        && mv.from_where == pb::EntityArea::Hand as i32
                        && matches!(
                            mv.reason,
                            x if x == pb::MoveEntityReason::Equip as i32
                                || x == pb::MoveEntityReason::CreateSupport as i32
                        )
                    {
                        let did = mv.entity.as_ref().map_or(0, |e| e.definition_id as u32);
                        let def_idx = REGISTRY_V2.find_entity(did).unwrap_or(INVALID_DEF);
                        self.push_entry(HistoryEntry {
                            kind: history_kind::PLAY_CARD,
                            actor: from_w as u8,
                            def_idx,
                            param: 0,
                            dice_spent: last_dice_spent[from_w],
                        });
                        last_dice_spent[from_w] = 0;
                    }
                }
                pb::exposed_mutation::Mutation::SetPlayerFlag(pf) => {
                    let w = (pf.who as usize) & 1;
                    if pf.flag_name == pb::PlayerFlag::DeclaredEnd as i32 && pf.flag_value {
                        if self.first_end_player > 1 {
                            self.first_end_player = w as u8;
                        }
                        self.push_entry(HistoryEntry {
                            kind: history_kind::DECLARE_END,
                            actor: w as u8,
                            def_idx: INVALID_DEF,
                            param: 0,
                            dice_spent: 0,
                        });
                    }
                }
                pb::exposed_mutation::Mutation::Damage(dmg) => {
                    if dmg.cause_defeated
                        && let Some(st) = notif.state.as_ref().or(self.prev_state.as_ref())
                    {
                        for (pi, p) in st.player.iter().take(2).enumerate() {
                            if p.character.iter().any(|c| c.id == dmg.target_id) {
                                self.has_defeated_this_round[pi] = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(st) = notif.state.as_ref() {
            if st.round_number > self.last_round {
                self.last_round = st.round_number;
            }
            self.prev_state = Some(st.clone());
        }
    }

    /// Fallback state-diff observer when only `pb::State` snapshots (without `mutation`) are available.
    pub fn observe(&mut self, next: &pb::State) {
        if next.player.len() < 2 {
            return;
        }
        if next.round_number > self.last_round {
            self.first_end_player = 255;
            self.plunging = [PlungingKind::None; 2];
            self.has_defeated_this_round = [false; 2];
            self.last_round = next.round_number;
        }
        if let Some(prev) = self.prev_state.as_ref().cloned()
            && prev.player.len() >= 2
        {
            for who in 0..2usize {
                let p0 = &prev.player[who];
                let p1 = &next.player[who];
                let opp0 = &prev.player[who ^ 1];
                let opp1 = &next.player[who ^ 1];
                let dice_spent = p0.dice.len().saturating_sub(p1.dice.len()).min(16) as u8;

                let defeated0 = p0.character.iter().filter(|c| c.defeated).count();
                let defeated1 = p1.character.iter().filter(|c| c.defeated).count();
                if defeated1 > defeated0 {
                    self.has_defeated_this_round[who] = true;
                }

                if !p0.declared_end && p1.declared_end {
                    if self.first_end_player > 1 {
                        self.first_end_player = who as u8;
                    }
                    self.push_entry(HistoryEntry {
                        kind: history_kind::DECLARE_END,
                        actor: who as u8,
                        def_idx: INVALID_DEF,
                        param: 0,
                        dice_spent: 0,
                    });
                } else if p0.active_character_id != p1.active_character_id
                    && let Some(aid) = p1.active_character_id
                {
                    self.plunging[who] = PlungingKind::Eligible;
                    let def_idx = p1
                        .character
                        .iter()
                        .find(|c| c.id == aid)
                        .and_then(|c| REGISTRY_V2.find_char(c.definition_id as u32))
                        .unwrap_or(INVALID_DEF);
                    self.push_entry(HistoryEntry {
                        kind: history_kind::SWITCH_ACTIVE,
                        actor: who as u8,
                        def_idx,
                        param: 0,
                        dice_spent,
                    });
                } else if p1.support.len() > p0.support.len() {
                    let def_idx = p1
                        .support
                        .last()
                        .and_then(|sp| REGISTRY_V2.find_entity(sp.definition_id as u32))
                        .unwrap_or(INVALID_DEF);
                    self.push_entry(HistoryEntry {
                        kind: history_kind::PLAY_CARD,
                        actor: who as u8,
                        def_idx,
                        param: 0,
                        dice_spent,
                    });
                } else if p0.hand_card.len() > p1.hand_card.len() {
                    let kind = if dice_spent == 0
                        && p0.dice.len() == p1.dice.len()
                        && p0.dice != p1.dice
                    {
                        history_kind::ELEMENTAL_TUNING
                    } else {
                        history_kind::PLAY_CARD
                    };
                    self.push_entry(HistoryEntry {
                        kind,
                        actor: who as u8,
                        def_idx: INVALID_DEF,
                        param: 0,
                        dice_spent,
                    });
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
                        self.plunging[who] = PlungingKind::None;
                        self.push_entry(HistoryEntry {
                            kind: history_kind::USE_SKILL,
                            actor: who as u8,
                            def_idx: INVALID_DEF,
                            param: 0,
                            dice_spent,
                        });
                    }
                }
            }
        }
        self.prev_state = Some(next.clone());
    }
}

/// Reconstruct a `retaim_core::v2::game::GameV2` shadow copy from a live `pb::State` + `pb::Request`
/// so test-time SO-ISMCTS search and single-encoder inference run directly on `packages/server` matches.
pub fn reconstruct_shadow_game_state(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    tracker: &LiveHistoryTracker,
) -> Option<GameV2> {
    reconstruct_shadow_game_inner(state, my_who, Some(req), tracker, None, false)
}

/// Reconstruct shadow `GameV2` with optional `own_deck` so live SO-ISMCTS uses our real
/// remaining draw pile instead of generic placeholders.
pub fn reconstruct_shadow_game_state_with_deck(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    tracker: &LiveHistoryTracker,
    own_deck: Option<&DeckPayload>,
) -> Option<GameV2> {
    reconstruct_shadow_game_inner(state, my_who, Some(req), tracker, own_deck, false)
}

fn fill_entity_vars<const K: usize>(
    def_idx: DefIdx,
    var_name: Option<&str>,
    var_val: Option<i32>,
    has_usage_per_round: Option<bool>,
) -> [i32; K] {
    let reg = &REGISTRY_V2;
    let ed = &reg.entities[def_idx as usize];
    let mut vars = compute_inserted_vars::<K>(ed.var_configs, None, &[], false);
    let mut explicitly_set_slot = None;
    if let Some(val) = var_val {
        let target_slot = var_name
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
    if has_usage_per_round == Some(false)
        && let Some(uslot) = ed
            .var_configs
            .iter()
            .position(|vc| vc.var_id == VAR_USAGEPERROUND)
        && uslot < K
        && explicitly_set_slot != Some(uslot)
    {
        vars[uslot] = 0;
    }
    vars
}

fn reconstruct_shadow_game_inner(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    tracker: &LiveHistoryTracker,
    own_deck: Option<&DeckPayload>,
    allow_missing_req: bool,
) -> Option<GameV2> {
    if state.player.len() < 2 {
        return None;
    }
    let me = my_who & 1;
    let reg = &REGISTRY_V2;
    let fallback_card = reg.find_entity(332004).unwrap_or(0);
    let mut next_uid = 1u16;
    let mut alloc_uid = || -> Uid {
        let u = Uid(next_uid);
        next_uid = next_uid.wrapping_add(1).max(1);
        u
    };

    let phase = match state.phase {
        0 => PhaseKind::InitHands,
        1 => PhaseKind::InitActives,
        2 => PhaseKind::Roll,
        3 => PhaseKind::Action,
        4 => PhaseKind::End,
        _ => PhaseKind::GameEnd,
    };

    let waiting = match req.and_then(|r| r.request.as_ref()) {
        Some(pb::request::Request::SwitchHands(_)) => WaitingV2::SwitchHands { who: me as u8 },
        Some(pb::request::Request::ChooseActive(_)) => WaitingV2::ChooseActive {
            who: me as u8,
            is_init: state.phase == pb::PhaseType::InitActives as i32,
        },
        Some(pb::request::Request::RerollDice(_)) => WaitingV2::RerollDice {
            who: me as u8,
            remaining: 1,
        },
        Some(pb::request::Request::Action(_)) => WaitingV2::Action { who: me as u8 },
        Some(pb::request::Request::SelectCard(sc)) => {
            let mut cands = [INVALID_DEF; 5];
            let cnt = sc.candidate_definition_ids.len().min(5);
            for (i, &did) in sc.candidate_definition_ids.iter().take(5).enumerate() {
                cands[i] = reg.find_entity(did as u32).unwrap_or(fallback_card);
            }
            WaitingV2::SelectCard {
                who: me as u8,
                count: cnt.max(1) as u8,
                candidates: cands,
                kind: 0,
            }
        }
        Some(pb::request::Request::SelectOption(so)) => WaitingV2::SelectOption {
            who: me as u8,
            count: so.options.len().clamp(1, 5) as u8,
        },
        None => {
            if !allow_missing_req {
                return None;
            }
            match phase {
                PhaseKind::InitHands => WaitingV2::SwitchHands { who: me as u8 },
                PhaseKind::InitActives => WaitingV2::ChooseActive {
                    who: me as u8,
                    is_init: true,
                },
                PhaseKind::Roll => WaitingV2::RerollDice {
                    who: me as u8,
                    remaining: 1,
                },
                PhaseKind::GameEnd => WaitingV2::GameOver,
                _ => WaitingV2::Action { who: me as u8 },
            }
        }
    };
    let should_recover_active = !matches!(phase, PhaseKind::InitHands | PhaseKind::InitActives)
        && !matches!(waiting, WaitingV2::ChooseActive { .. });

    let mut players = [PlayerStateV2::default(), PlayerStateV2::default()];
    for (p_idx, pb_p) in state.player.iter().take(2).enumerate() {
        let mut ps = PlayerStateV2 {
            who: p_idx as u8,
            ..PlayerStateV2::default()
        };
        if pb_p.character.len() < 3 {
            return None;
        }
        let mut seen_own_board_cards: Vec<u32> = Vec::new();
        for (c_idx, pb_ch) in pb_p.character.iter().take(3).enumerate() {
            let def_idx = reg.find_char(pb_ch.definition_id as u32)?;
            let cdef = &reg.characters[def_idx as usize];
            let ch_uid = alloc_uid();
            let mut extra_vars = [0i32; 4];
            if let Some(ref sname) = pb_ch.special_energy_name
                && let Some(vid) = reg.find_var_id(sname)
                && let Some(slot) = cdef.var_configs.iter().position(|vc| vc.var_id == vid)
            {
                let extra_idx = cdef.var_configs[..slot]
                    .iter()
                    .filter(|vc| !retaim_core::v2::primitives::is_core_char_var_id(vc.var_id))
                    .count();
                if extra_idx < extra_vars.len() {
                    extra_vars[extra_idx] = pb_ch.energy;
                }
            }
            let mut ch = CharInst {
                uid: ch_uid,
                def_idx,
                entry_status: EntryStatusKind::Settled,
                hp: pb_ch.health.max(0),
                max_hp: pb_ch.max_health.max(1),
                energy: if pb_ch.special_energy_name.is_some() {
                    0
                } else {
                    pb_ch.energy.clamp(0, pb_ch.max_energy.max(0))
                },
                max_energy: if pb_ch.special_energy_name.is_some() {
                    cdef.max_energy
                } else {
                    pb_ch.max_energy.max(0)
                },
                alive: !pb_ch.defeated && pb_ch.health > 0,
                aura: AuraKind::from_u8(pb_ch.aura as u8),
                extra_vars,
                entities: Default::default(),
            };
            for ent in pb_ch.entity.iter().take(MAX_CHAR_ENTITIES) {
                let did = ent.definition_id as u32;
                if let Some(edef_idx) = reg.find_entity(did) {
                    if p_idx == me {
                        seen_own_board_cards.push(did);
                    }
                    let vars = fill_entity_vars::<3>(
                        edef_idx,
                        ent.variable_name.as_deref(),
                        ent.variable_value,
                        Some(ent.has_usage_per_round),
                    );
                    ch.entities.push(CharEntityInst {
                        uid: alloc_uid(),
                        def_idx: edef_idx,
                        entry_status: EntryStatusKind::Settled,
                        vars,
                    });
                }
            }
            if pb_p.active_character_id == Some(pb_ch.id) {
                ps.active_char_uid = ch_uid;
            }
            ps.characters[c_idx] = ch;
        }

        let mut pool = DicePoolV2::EMPTY;
        for &d in &pb_p.dice {
            let dk = DiceKind::from_u8(d as u8);
            if dk.is_basic_elem() || dk == DiceKind::OmniOrAligned {
                pool.add(dk, 1);
            }
        }
        ps.dice = pool;
        ps.declared_end = pb_p.declared_end;
        ps.legend_used = pb_p.legend_used;
        ps.can_charged = ps.dice.total().is_multiple_of(2);
        ps.plunging = tracker.plunging(p_idx);
        ps.has_defeated = tracker.has_defeated_this_round(p_idx);

        // Hands + attachments
        for hc in pb_p.hand_card.iter().take(MAX_HANDS) {
            let cid = if p_idx == me {
                let did = hc.definition_id as u32;
                if did != 0 {
                    seen_own_board_cards.push(did);
                }
                reg.find_entity(did).unwrap_or(fallback_card)
            } else {
                fallback_card
            };
            let card_uid = alloc_uid();
            ps.hands.push(CardInst {
                uid: card_uid,
                def_idx: cid,
                entry_status: EntryStatusKind::Settled,
                not_initial: false,
                uninit_vars: false,
                vars: [0; 3],
            });
            for att in &hc.attachment {
                if ps.attachments.len() >= MAX_ATTACHMENTS_PER_PLAYER {
                    break;
                }
                let adid = att.definition_id as u32;
                if let Some(aidx) = reg.find_entity(adid) {
                    let layer =
                        att.variable_value
                            .unwrap_or(if adid == common_id::NO_TUNING_ALLOWED {
                                0
                            } else {
                                1
                            });
                    ps.attachments.push(AttachmentInst {
                        uid: alloc_uid(),
                        host_uid: card_uid,
                        def_idx: aidx,
                        entry_status: EntryStatusKind::Settled,
                        layer,
                    });
                }
            }
        }

        for sm in pb_p.summon.iter().take(MAX_SUMMONS) {
            if let Some(sidx) = reg.find_entity(sm.definition_id as u32) {
                let vars = fill_entity_vars::<4>(
                    sidx,
                    sm.variable_name.as_deref(),
                    sm.variable_value,
                    Some(sm.has_usage_per_round),
                );
                ps.summons.push(SummonInst {
                    uid: alloc_uid(),
                    def_idx: sidx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
            }
        }
        for sp in pb_p.support.iter().take(MAX_SUPPORTS) {
            let sid = sp.definition_id as u32;
            if let Some(sidx) = reg.find_entity(sid) {
                if p_idx == me {
                    seen_own_board_cards.push(sid);
                }
                let vars = fill_entity_vars::<4>(
                    sidx,
                    sp.variable_name.as_deref(),
                    sp.variable_value,
                    Some(sp.has_usage_per_round),
                );
                ps.supports.push(SupportInst {
                    uid: alloc_uid(),
                    def_idx: sidx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
            }
        }
        for cs in pb_p.combat_status.iter().take(MAX_COMBAT_STATUSES) {
            if let Some(cidx) = reg.find_entity(cs.definition_id as u32) {
                let vars = fill_entity_vars::<6>(
                    cidx,
                    cs.variable_name.as_deref(),
                    cs.variable_value,
                    Some(cs.has_usage_per_round),
                );
                ps.combat_statuses.push(CombatStatusInst {
                    uid: alloc_uid(),
                    def_idx: cidx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
            }
        }

        let target_pile_len = pb_p.pile_card.len().min(MAX_PILE);
        if p_idx == me
            && let Some(deck) = own_deck
        {
            let mut rem_counts: HashMap<u32, usize> = HashMap::with_capacity(30);
            for &cid in &deck.cards {
                *rem_counts.entry(cid).or_insert(0) += 1;
            }
            for &cid in seen_own_board_cards
                .iter()
                .chain(tracker.my_spent_cards.iter())
            {
                if let Some(cnt) = rem_counts.get_mut(&cid)
                    && *cnt > 0
                {
                    *cnt -= 1;
                }
            }
            let mut remaining: Vec<DefIdx> = Vec::with_capacity(target_pile_len);
            for &cid in &deck.cards {
                if remaining.len() >= target_pile_len {
                    break;
                }
                if let Some(cnt) = rem_counts.get_mut(&cid)
                    && *cnt > 0
                {
                    *cnt -= 1;
                    remaining.push(reg.find_entity(cid).unwrap_or(fallback_card));
                }
            }
            while remaining.len() < target_pile_len {
                remaining.push(fallback_card);
            }
            for def_idx in remaining {
                ps.pile.push(CardInst {
                    uid: alloc_uid(),
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    uninit_vars: false,
                    vars: [0; 3],
                });
            }
        } else {
            for _ in 0..target_pile_len {
                ps.pile.push(CardInst {
                    uid: alloc_uid(),
                    def_idx: fallback_card,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    uninit_vars: false,
                    vars: [0; 3],
                });
            }
        }

        if should_recover_active
            && !ps
                .characters
                .iter()
                .any(|c| c.uid == ps.active_char_uid && c.alive)
            && let Some(ch) = ps.characters.iter().find(|c| c.alive)
        {
            ps.active_char_uid = ch.uid;
        }
        ps.listen_dirty = true;
        players[p_idx] = ps;
    }

    let first_end_player = if tracker.first_end_player() <= 1 {
        tracker.first_end_player()
    } else if players[0].declared_end && !players[1].declared_end {
        0
    } else if players[1].declared_end && !players[0].declared_end {
        1
    } else {
        255
    };

    let mut gs = GameStateV2 {
        players,
        extensions: ExtensionsState {
            active_mask: if reg.extensions.len() >= 16 {
                u16::MAX
            } else {
                (1u16 << reg.extensions.len()) - 1
            },
            ..ExtensionsState::default()
        },
        config: GameConfigV2::default(),
        rng: RngV2::new_exact(1337),
        next_uid,
        phase,
        prev_phase: None,
        round: state.round_number.max(0) as u16,
        current_turn: state.current_turn.clamp(0, 1) as u8,
        first_end_player,
        winner: if let Some(w) = state.winner {
            w.clamp(0, 1) as u8
        } else {
            255
        },
        waiting,
        step_count: 0,
    };
    ensure_listen_masks(reg, &mut gs);

    let mut game = GameV2::from_raw_state(reg, gs);
    // Preserve exact waiting prompt (from_raw_state resets InitHands/InitActives stack)
    game.state.waiting = waiting;
    for entry in tracker.newest_first().iter().rev() {
        game.history.push_front(*entry);
    }
    Some(game)
}
