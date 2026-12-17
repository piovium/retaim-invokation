// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation Entity-Centric observation encoder for Burn Transformer + Asymmetric Actor-Critic.
//
// Outputs:
// - `actor_obs`:  [f32; ACTOR_OBS_DIM]  — strictly legal partial-information view for Actor
// - `critic_obs`: [f32; CRITIC_OBS_DIM] — actor_obs + privileged opponent hand/pile features for Critic
// - `action_mask`: [bool; ACTION_SPACE_SIZE]

use std::sync::LazyLock;

use crate::action::ACTION_SPACE_SIZE;
use crate::card_def::{CardDef, EffectOp, Registry, TriggerKind};
use crate::engine::legal_action_mask;
use crate::generated_registry::FULL_REGISTRY;
use crate::state::{GameState, MAX_HISTORY, PlayerState, WaitingFor, history_kind};
use crate::types::INVALID_DEF;

static FULL_CARD_SEMANTICS: LazyLock<Box<[[f32; 7]]>> = LazyLock::new(|| {
    FULL_REGISTRY
        .cards
        .iter()
        .map(|cdef| {
            let mut f = [0.0f32; 7];
            compute_card_semantics(cdef, &mut f);
            f
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
});

/// Global scalar features (phase, round, turn, dice pools, flags).
pub const GLOBAL_FEAT_DIM: usize = 32;
/// Number of entity tokens for Transformer encoder:
/// 3 my chars + 3 opp chars + 10 my hands + 4 my summons + 4 opp summons + 4 my supports + 4 opp supports + 8 action history = 40 tokens.
pub const NUM_ENTITY_TOKENS: usize = 40;
/// Per-token numeric feature dimension (excluding card/char/skill embedding ID).
pub const TOKEN_FEAT_DIM: usize = 16;

/// Flat actor observation vector: GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * (1 + TOKEN_FEAT_DIM)
/// where the first element of each token is its normalized/integer DefIdx slot (also exported separately).
pub const ACTOR_OBS_DIM: usize = GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM;

/// Privileged opponent features appended only for training Critic (Asymmetric Actor-Critic):
/// 10 opponent hand DefIdx / cost / food / fast features + pile stats = 48 floats.
pub const PRIVILEGED_DIM: usize = 48;
pub const CRITIC_OBS_DIM: usize = ACTOR_OBS_DIM + PRIVILEGED_DIM;

// Reciprocal constants to avoid IEEE-754 non-power-of-two `divss` instructions in hot encoding loops.
const INV_3: f32 = 1.0 / 3.0;
const INV_5: f32 = 1.0 / 5.0;
const INV_6: f32 = 1.0 / 6.0;
const INV_10: f32 = 1.0 / 10.0;
const INV_12: f32 = 1.0 / 12.0;
const INV_15: f32 = 1.0 / 15.0;
const INV_30: f32 = 1.0 / 30.0;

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
    actor_out[0] = state.round as f32 * INV_15;
    actor_out[1] = (state.phase as u8) as f32 * INV_5;
    match state.waiting {
        WaitingFor::InitHands { .. } => actor_out[2] = 1.0,
        WaitingFor::InitActive { .. } => actor_out[3] = 1.0,
        WaitingFor::Reroll { .. } => actor_out[4] = 1.0,
        WaitingFor::Action { .. } => actor_out[5] = 1.0,
        WaitingFor::DefeatedSwitch { .. } => actor_out[6] = 1.0,
        WaitingFor::GameOver => {}
    }

    // My dice counts (8)
    for (i, slot) in actor_out[7..15].iter_mut().enumerate() {
        *slot = p_me.dice.count_idx(i) as f32 * 0.125;
    }
    actor_out[15] = p_me.dice.total() as f32 * 0.0625;
    actor_out[16] = p_opp.dice.total() as f32 * 0.0625;
    actor_out[17] = p_me.hands.len() as f32 * INV_10;
    actor_out[18] = p_opp.hands.len() as f32 * INV_10;
    actor_out[19] = p_me.pile.len() as f32 * INV_30;
    actor_out[20] = p_opp.pile.len() as f32 * INV_30;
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
    actor_out[28] = p_me.alive_count() as f32 * INV_3;
    actor_out[29] = p_opp.alive_count() as f32 * INV_3;
    actor_out[30] = p_me.combat_statuses.len() as f32 * 0.125;
    actor_out[31] = p_opp.combat_statuses.len() as f32 * 0.125;

    // ---- 2. Entity Tokens (32 x 16) ----
    // 2a. My 3 characters (tokens 0..3) & Opp 3 characters (tokens 3..6)
    encode_characters(reg, p_me, true, actor_out, token_ids_out, 0);
    encode_characters(reg, p_opp, false, actor_out, token_ids_out, 3);

    // 2c. My hands (tokens 6..16) — iterate only occupied slots since buffer is zeroed
    for (h, hc) in p_me.hands.as_slice().iter().enumerate() {
        let tok = 6 + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        let cdef = &reg.cards[hc.def_idx as usize];
        token_ids_out[tok] = 200 + (hc.def_idx as i32);
        actor_out[base] = 1.0; // present
        actor_out[base + 1] = cdef.cost.total_dice() as f32 * INV_5;
        actor_out[base + 2] = cdef.cost.aligned as f32 * INV_3;
        actor_out[base + 3] = cdef.cost.void as f32 * INV_3;
        actor_out[base + 4] = if cdef.is_fast { 1.0 } else { 0.0 };
        actor_out[base + 5] = if cdef.is_food { 1.0 } else { 0.0 };
        actor_out[base + 6] = (cdef.kind as u8) as f32 * INV_6;
        actor_out[base + 7] = hc.cost_delta as f32 * INV_3;
        actor_out[base + 8] = h as f32 * INV_10;
        let sem = &FULL_CARD_SEMANTICS[hc.def_idx as usize];
        actor_out[base + 9..base + 16].copy_from_slice(sem);
    }

    // 2d. My 4 summons (tokens 16..20) & Opp 4 summons (tokens 20..24)
    encode_summons(p_me, true, actor_out, token_ids_out, 16);
    encode_summons(p_opp, false, actor_out, token_ids_out, 20);

    // 2e. My 4 supports (tokens 24..28) & Opp 4 supports (tokens 28..32)
    encode_supports(p_me, true, actor_out, token_ids_out, 24);
    encode_supports(p_opp, false, actor_out, token_ids_out, 28);

    // 2f. Recent observable action history (tokens 32..40, newest first — Metamon-style opponent modeling)
    encode_history(state, me as u8, actor_out, token_ids_out, 32);

    // ---- 3. Privileged Critic features (opponent hidden hand & dice distribution) ----
    for (i, slot) in critic_priv_out.iter_mut().enumerate().take(8) {
        *slot = p_opp.dice.count_idx(i) as f32 * 0.125;
    }
    for (h, hc) in p_opp.hands.as_slice().iter().enumerate() {
        let cdef = &reg.cards[hc.def_idx as usize];
        let off = 8 + h * 4;
        critic_priv_out[off] = 1.0;
        critic_priv_out[off + 1] = cdef.cost.total_dice() as f32 * INV_5;
        critic_priv_out[off + 2] = if cdef.is_food { 1.0 } else { 0.0 };
        critic_priv_out[off + 3] = if cdef.is_fast { 1.0 } else { 0.0 };
    }
}

fn encode_characters(
    reg: &Registry,
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    for (c, ch) in p.characters.iter().enumerate() {
        let cdef = &reg.characters[ch.def_idx as usize];
        let tok = start_tok + c;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 1 + (ch.def_idx as i32);
        actor_out[base] = 1.0; // present
        actor_out[base + 1] = side;
        actor_out[base + 2] = if ch.is_alive() { 1.0 } else { 0.0 };
        actor_out[base + 3] = if p.active_idx as usize == c { 1.0 } else { 0.0 };
        actor_out[base + 4] = ch.hp as f32 * INV_12;
        actor_out[base + 5] = ch.max_hp as f32 * INV_12;
        actor_out[base + 6] = ch.energy as f32 * INV_3;
        actor_out[base + 7] = ch.max_energy as f32 * INV_3;
        actor_out[base + 8] = (cdef.element as u8) as f32 * 0.125;
        actor_out[base + 9] = (ch.aura.table_idx() as f32) * INV_6;
        actor_out[base + 10] = if ch.satiated { 1.0 } else { 0.0 };
        actor_out[base + 11] = ch.statuses.len() as f32 * 0.125;
        actor_out[base + 12] = c as f32 * 0.5;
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
    }
}

fn encode_summons(
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    for (s, sm) in p.summons.as_slice().iter().enumerate() {
        let tok = start_tok + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 1000 + (sm.def_idx as i32);
        actor_out[base] = 1.0;
        actor_out[base + 1] = side;
        actor_out[base + 2] = sm.usage as f32 * 0.25;
    }
}

fn encode_supports(
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    for (s, sp) in p.supports.as_slice().iter().enumerate() {
        let tok = start_tok + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 200 + (sp.def_idx as i32);
        actor_out[base] = 1.0;
        actor_out[base + 1] = side;
        actor_out[base + 2] = if sp.usage == 255 {
            1.0
        } else {
            sp.usage as f32 * 0.25
        };
        actor_out[base + 3] = sp.counter as f32 * INV_3;
    }
}

/// Cardsformer-style structural mechanic summary for fast generalization across all 629 cards.
#[inline]
pub fn encode_card_semantics(cdef: &CardDef, out: &mut [f32]) {
    compute_card_semantics(cdef, out);
}

#[inline]
fn compute_card_semantics(cdef: &CardDef, out: &mut [f32]) {
    let mut dmg = 0i8;
    let mut heal = 0i8;
    let mut draw = 0u8;
    let mut resource = 0u8;
    let mut creates_entity = false;
    for op in cdef.play_ops {
        match *op {
            EffectOp::DamageActive { value, .. } | EffectOp::DamageOppStandby { value, .. } => {
                dmg = dmg.saturating_add(value);
            }
            EffectOp::HealTarget { value } | EffectOp::HealAllMy { value } => {
                heal = heal.saturating_add(value);
            }
            EffectOp::DrawCards { count } => draw = draw.saturating_add(count),
            EffectOp::GenerateDice { count, .. }
            | EffectOp::ConvertToOmni { count }
            | EffectOp::GainEnergy { value: count } => {
                resource = resource.saturating_add(count);
            }
            EffectOp::TransferStandbyEnergy => resource = resource.saturating_add(2),
            EffectOp::GainShield { value } | EffectOp::AddShieldToCombatStatus { value } => {
                heal = heal.saturating_add(value)
            }
            EffectOp::CreateSummon { .. }
            | EffectOp::AddCombatStatus { .. }
            | EffectOp::AddCharStatus { .. }
            | EffectOp::TriggerSkill { .. }
            | EffectOp::SwitchNextMyChar
            | EffectOp::ForceSwitchOpp { .. }
            | EffectOp::ApplySelfAura { .. } => creates_entity = true,
            EffectOp::CreateHandCard { .. } => draw = draw.saturating_add(1),
            _ => {}
        }
    }
    let has_ongoing = if cdef.ongoing_triggers.iter().any(|tr| {
        matches!(
            tr,
            TriggerKind::IncreaseDamage { .. }
                | TriggerKind::ReduceDamage { .. }
                | TriggerKind::ModifySwitch { .. }
                | TriggerKind::ModifyCardOrSkillCost { .. }
                | TriggerKind::RoundStartOps { .. }
                | TriggerKind::EndPhaseOps { .. }
                | TriggerKind::AfterSkillOps { .. }
                | TriggerKind::LibenCollect
        )
    }) {
        1.0
    } else {
        0.0
    };
    out[0] = dmg as f32 * INV_5;
    out[1] = heal as f32 * 0.25;
    out[2] = draw as f32 * INV_3;
    out[3] = resource as f32 * 0.25;
    out[4] = if creates_entity { 1.0 } else { 0.0 };
    out[5] = has_ongoing;
    out[6] = if cdef.is_legend { 1.0 } else { 0.0 };
}

#[inline]
fn encode_history(
    state: &GameState,
    me: u8,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let hlen = (state.history_len as usize).min(MAX_HISTORY);
    for age in 0..hlen {
        let Some(entry) = state.history_newest(age) else {
            break;
        };
        let tok = start_tok + age;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        let is_me = entry.who == me;
        token_ids_out[tok] = if entry.def_idx == INVALID_DEF {
            0
        } else {
            match entry.kind {
                history_kind::USE_SKILL => 1500 + (entry.def_idx as i32),
                history_kind::PLAY_CARD => 200 + (entry.def_idx as i32),
                history_kind::SWITCH_ACTIVE => 1 + (entry.def_idx as i32),
                // Opponent's tuned card is hidden in official rules -> zero information leak
                history_kind::ELEMENTAL_TUNING if is_me => 200 + (entry.def_idx as i32),
                _ => 0,
            }
        };
        actor_out[base] = 1.0; // present
        actor_out[base + 1] = if is_me { 1.0 } else { -1.0 };
        actor_out[base + 2] = entry.kind as f32 * INV_5;
        actor_out[base + 3] = (MAX_HISTORY - age) as f32 * 0.125;
        actor_out[base + 4] = entry.round as f32 * INV_15;
        actor_out[base + 5] = entry.meta as f32 * INV_5;
        let kind_slot = (entry.kind as usize).saturating_sub(1);
        if kind_slot < 5 {
            actor_out[base + 6 + kind_slot] = 1.0;
        }
    }
}
