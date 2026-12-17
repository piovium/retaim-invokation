// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation Entity-Centric observation encoder for PyTorch Transformer + Asymmetric Actor-Critic.
//
// Outputs:
// - `actor_obs`:  [f32; ACTOR_OBS_DIM]  — strictly legal partial-information view for Actor
// - `critic_obs`: [f32; CRITIC_OBS_DIM] — actor_obs + privileged opponent hand/pile features for Critic
// - `action_mask`: [bool; ACTION_SPACE_SIZE]

use crate::action::ACTION_SPACE_SIZE;
use crate::card_def::Registry;
use crate::engine::legal_action_mask;
use crate::state::{
    GameState, MAX_CHARS, MAX_HANDS, MAX_SUMMONS, MAX_SUPPORTS, PlayerState, WaitingFor,
};

/// Global scalar features (phase, round, turn, dice pools, flags).
pub const GLOBAL_FEAT_DIM: usize = 32;
/// Number of entity tokens for Transformer encoder:
/// 3 my chars + 3 opp chars + 10 my hands + 4 my summons + 4 opp summons + 4 my supports + 4 opp supports = 32 tokens.
pub const NUM_ENTITY_TOKENS: usize = 32;
/// Per-token numeric feature dimension (excluding card/char embedding ID).
pub const TOKEN_FEAT_DIM: usize = 16;

/// Flat actor observation vector: GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * (1 + TOKEN_FEAT_DIM)
/// where the first element of each token is its normalized/integer DefIdx slot (also exported separately).
pub const ACTOR_OBS_DIM: usize = GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM;

/// Privileged opponent features appended only for training Critic (Asymmetric Actor-Critic):
/// 10 opponent hand DefIdx / cost / food / fast features + pile stats = 48 floats.
pub const PRIVILEGED_DIM: usize = 48;
pub const CRITIC_OBS_DIM: usize = ACTOR_OBS_DIM + PRIVILEGED_DIM;

/// Encode current perspective (`who = state.current_actor().unwrap_or(0)`) directly into pre-allocated slices.
pub fn encode_observation(
    reg: &Registry,
    state: &GameState,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    actor_out.fill(0.0);
    token_ids_out.fill(0);
    critic_priv_out.fill(0.0);
    legal_action_mask(reg, state, mask_out);

    let me = state.current_actor().unwrap_or(0) as usize;
    let opp = me ^ 1;
    let p_me = &state.players[me];
    let p_opp = &state.players[opp];

    // ---- 1. Global features [0..32] ----
    actor_out[0] = state.round as f32 / 15.0;
    actor_out[1] = (state.phase as u8) as f32 / 5.0;
    actor_out[2] = if matches!(state.waiting, WaitingFor::InitHands { .. }) {
        1.0
    } else {
        0.0
    };
    actor_out[3] = if matches!(state.waiting, WaitingFor::InitActive { .. }) {
        1.0
    } else {
        0.0
    };
    actor_out[4] = if matches!(state.waiting, WaitingFor::Reroll { .. }) {
        1.0
    } else {
        0.0
    };
    actor_out[5] = if matches!(state.waiting, WaitingFor::Action { .. }) {
        1.0
    } else {
        0.0
    };
    actor_out[6] = if matches!(state.waiting, WaitingFor::DefeatedSwitch { .. }) {
        1.0
    } else {
        0.0
    };

    // My dice counts (8)
    for i in 0..8 {
        actor_out[7 + i] = p_me.dice.count_idx(i) as f32 / 8.0;
    }
    actor_out[15] = p_me.dice.total() as f32 / 16.0;
    actor_out[16] = p_opp.dice.total() as f32 / 16.0;
    actor_out[17] = p_me.hands.len() as f32 / 10.0;
    actor_out[18] = p_opp.hands.len() as f32 / 10.0;
    actor_out[19] = p_me.pile.len() as f32 / 30.0;
    actor_out[20] = p_opp.pile.len() as f32 / 30.0;
    actor_out[21] = if p_me.declared_end { 1.0 } else { 0.0 };
    actor_out[22] = if p_opp.declared_end { 1.0 } else { 0.0 };
    actor_out[23] = if p_me.can_charged { 1.0 } else { 0.0 };
    actor_out[24] = if p_me.legend_used { 1.0 } else { 0.0 };
    actor_out[25] = if p_opp.legend_used { 1.0 } else { 0.0 };
    actor_out[26] = if state.first_end_player == me as u8 {
        1.0
    } else {
        0.0
    };
    actor_out[27] = if state.first_end_player == opp as u8 {
        1.0
    } else {
        0.0
    };
    actor_out[28] = p_me.alive_count() as f32 / 3.0;
    actor_out[29] = p_opp.alive_count() as f32 / 3.0;
    actor_out[30] = p_me.combat_statuses.len() as f32 / 8.0;
    actor_out[31] = p_opp.combat_statuses.len() as f32 / 8.0;

    // ---- 2. Entity Tokens (32 x 16) ----
    let mut tok = 0usize;

    // 2a. My 3 characters (tokens 0..3)
    encode_characters(reg, p_me, true, actor_out, token_ids_out, &mut tok);
    // 2b. Opp 3 characters (tokens 3..6)
    encode_characters(reg, p_opp, false, actor_out, token_ids_out, &mut tok);

    // 2c. My 10 hands (tokens 6..16)
    for h in 0..MAX_HANDS {
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        if let Some(hc) = p_me.hands.get(h) {
            let cdef = &reg.cards[hc.def_idx as usize];
            token_ids_out[tok] = 200 + (hc.def_idx as i32);
            actor_out[base] = 1.0; // present
            actor_out[base + 1] = cdef.cost.total_dice() as f32 / 5.0;
            actor_out[base + 2] = cdef.cost.aligned as f32 / 3.0;
            actor_out[base + 3] = cdef.cost.void as f32 / 3.0;
            actor_out[base + 4] = if cdef.is_fast { 1.0 } else { 0.0 };
            actor_out[base + 5] = if cdef.is_food { 1.0 } else { 0.0 };
            actor_out[base + 6] = (cdef.kind as u8) as f32 / 6.0;
            actor_out[base + 7] = hc.cost_delta as f32 / 3.0;
            actor_out[base + 8] = h as f32 / 10.0;
        }
        tok += 1;
    }

    // 2d. My 4 summons (tokens 16..20) & Opp 4 summons (tokens 20..24)
    encode_summons(p_me, true, actor_out, token_ids_out, &mut tok);
    encode_summons(p_opp, false, actor_out, token_ids_out, &mut tok);

    // 2e. My 4 supports (tokens 24..28) & Opp 4 supports (tokens 28..32)
    encode_supports(p_me, true, actor_out, token_ids_out, &mut tok);
    encode_supports(p_opp, false, actor_out, token_ids_out, &mut tok);

    debug_assert_eq!(tok, NUM_ENTITY_TOKENS);

    // ---- 3. Privileged Critic features (opponent hidden hand & dice distribution) ----
    for (i, slot) in critic_priv_out.iter_mut().enumerate().take(8) {
        *slot = p_opp.dice.count_idx(i) as f32 / 8.0;
    }
    for h in 0..MAX_HANDS {
        if let Some(hc) = p_opp.hands.get(h) {
            let cdef = &reg.cards[hc.def_idx as usize];
            let off = 8 + h * 4;
            critic_priv_out[off] = 1.0;
            critic_priv_out[off + 1] = cdef.cost.total_dice() as f32 / 5.0;
            critic_priv_out[off + 2] = if cdef.is_food { 1.0 } else { 0.0 };
            critic_priv_out[off + 3] = if cdef.is_fast { 1.0 } else { 0.0 };
        }
    }
}

fn encode_characters(
    reg: &Registry,
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok: &mut usize,
) {
    for c in 0..MAX_CHARS {
        let ch = &p.characters[c];
        let cdef = &reg.characters[ch.def_idx as usize];
        let base = GLOBAL_FEAT_DIM + (*tok) * TOKEN_FEAT_DIM;
        token_ids_out[*tok] = 1 + (ch.def_idx as i32);
        actor_out[base] = 1.0; // present
        actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
        actor_out[base + 2] = if ch.is_alive() { 1.0 } else { 0.0 };
        actor_out[base + 3] = if p.active_idx as usize == c { 1.0 } else { 0.0 };
        actor_out[base + 4] = ch.hp as f32 / 12.0;
        actor_out[base + 5] = ch.max_hp as f32 / 12.0;
        actor_out[base + 6] = ch.energy as f32 / 3.0;
        actor_out[base + 7] = ch.max_energy as f32 / 3.0;
        actor_out[base + 8] = (cdef.element as u8) as f32 / 8.0;
        actor_out[base + 9] = (ch.aura.table_idx() as f32) / 6.0;
        actor_out[base + 10] = if ch.satiated { 1.0 } else { 0.0 };
        actor_out[base + 11] = ch.statuses.len() as f32 / 8.0;
        actor_out[base + 12] = c as f32 / 2.0;
        actor_out[base + 13] = if ch.weapon_idx != crate::types::INVALID_DEF {
            1.0
        } else {
            0.0
        };
        actor_out[base + 14] = if ch.artifact_idx != crate::types::INVALID_DEF {
            1.0
        } else {
            0.0
        };
        actor_out[base + 15] = if ch.talent_idx != crate::types::INVALID_DEF {
            1.0
        } else {
            0.0
        };
        *tok += 1;
    }
}

fn encode_summons(
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok: &mut usize,
) {
    for s in 0..MAX_SUMMONS {
        let base = GLOBAL_FEAT_DIM + (*tok) * TOKEN_FEAT_DIM;
        if let Some(sm) = p.summons.get(s) {
            token_ids_out[*tok] = 1000 + (sm.def_idx as i32);
            actor_out[base] = 1.0;
            actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
            actor_out[base + 2] = sm.usage as f32 / 4.0;
        }
        *tok += 1;
    }
}

fn encode_supports(
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok: &mut usize,
) {
    for s in 0..MAX_SUPPORTS {
        let base = GLOBAL_FEAT_DIM + (*tok) * TOKEN_FEAT_DIM;
        if let Some(sp) = p.supports.get(s) {
            token_ids_out[*tok] = 200 + (sp.def_idx as i32);
            actor_out[base] = 1.0;
            actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
            actor_out[base + 2] = if sp.usage == 255 {
                1.0
            } else {
                sp.usage as f32 / 4.0
            };
            actor_out[base + 3] = sp.counter as f32 / 3.0;
        }
        *tok += 1;
    }
}
