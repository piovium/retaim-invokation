// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation SIMD + compile-time `.rodata` LUT observation encoder for Burn Transformer
// and Asymmetric Actor-Critic.
//
// Outputs:
// - `actor_obs`:  [f32; ACTOR_OBS_DIM]  — strictly legal partial-information view for Actor
// - `critic_obs`: [f32; CRITIC_OBS_DIM] — actor_obs + privileged opponent hand/pile features for Critic
// - `action_mask`: [bool; ACTION_SPACE_SIZE] or [f32; ACTION_SPACE_SIZE]

use crate::action::ACTION_SPACE_SIZE;
use crate::card_def::{CardDef, EffectOp, Registry, TriggerKind};
use crate::engine::legal_action_bits;
use crate::generated_registry::FULL_REGISTRY;
use crate::state::{
    GameState, MAX_HANDS, MAX_HISTORY, MAX_SUMMONS, MAX_SUPPORTS, PlayerState, WaitingFor,
    history_kind,
};
use crate::types::INVALID_DEF;

const NUM_FULL_CARDS: usize = FULL_REGISTRY.cards.len();
const NUM_FULL_CHARS: usize = FULL_REGISTRY.characters.len();

/// Global scalar features (phase, round, turn, dice pools, flags).
pub const GLOBAL_FEAT_DIM: usize = 32;
/// Number of entity tokens for Transformer encoder:
/// 3 my chars + 3 opp chars + 10 my hands + 4 my summons + 4 opp summons + 4 my supports + 4 opp supports + 8 action history = 40 tokens.
pub const NUM_ENTITY_TOKENS: usize = 40;
/// Per-token numeric feature dimension (excluding card/char/skill embedding ID).
pub const TOKEN_FEAT_DIM: usize = 16;

/// Compile-time namespace guardrails: prevent silent embedding ID collisions as GI adds entities.
const _: () = assert!(1 + FULL_REGISTRY.characters.len() < 200);
const _: () = assert!(200 + FULL_REGISTRY.cards.len() < 1000);
const _: () = assert!(1000 + FULL_REGISTRY.summons.len() < 1500);
const _: () = assert!(1500 + FULL_REGISTRY.skills.len() < 4500);

/// Flat actor observation vector: `GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM`.
/// Entity embedding IDs are exported separately in `token_ids_out: [i32; NUM_ENTITY_TOKENS]`.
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

#[repr(align(64))]
struct AlignedCardRow([f32; TOKEN_FEAT_DIM]);

#[repr(align(16))]
struct AlignedOppCardRow([f32; 4]);

/// 64-byte cache-line-aligned precomputed hand-card feature rows (40 KB total).
/// Encoding a hand card becomes a single 64B SIMD copy + 2 scalar patches (`cost_delta`, `slot`),
/// eliminating all runtime reads from the 72 KB `reg.cards` table.
static FULL_CARD_ROW_LUT: [AlignedCardRow; NUM_FULL_CARDS] = {
    let mut table = [const { AlignedCardRow([0.0f32; TOKEN_FEAT_DIM]) }; NUM_FULL_CARDS];
    let mut i = 0;
    while i < NUM_FULL_CARDS {
        table[i] = AlignedCardRow(compute_card_row_const(&FULL_REGISTRY.cards[i]));
        i += 1;
    }
    table
};

/// 16-byte-aligned opponent privileged hand card rows (10 KB total, fits in L1d).
static FULL_CARD_OPP_LUT: [AlignedOppCardRow; NUM_FULL_CARDS] = {
    let mut table = [const { AlignedOppCardRow([0.0f32; 4]) }; NUM_FULL_CARDS];
    let mut i = 0;
    while i < NUM_FULL_CARDS {
        let c = &FULL_REGISTRY.cards[i];
        table[i] = AlignedOppCardRow([
            1.0,
            c.cost.total_dice() as f32 * INV_5,
            if c.is_food { 1.0 } else { 0.0 },
            if c.is_fast { 1.0 } else { 0.0 },
        ]);
        i += 1;
    }
    table
};

/// Compact 628-byte character element LUT in L1d (avoids chasing 72B `CharacterDef` structs).
static FULL_CHAR_ELEM_LUT: [f32; NUM_FULL_CHARS] = {
    let mut table = [0.0f32; NUM_FULL_CHARS];
    let mut i = 0;
    while i < NUM_FULL_CHARS {
        table[i] = (FULL_REGISTRY.characters[i].element as u8) as f32 * 0.125;
        i += 1;
    }
    table
};

/// Branchless support usage normalization LUT (`255 -> 1.0`, else `u * 0.25`).
static SUPPORT_USAGE_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 255 {
        table[i] = (i as f32) * 0.25;
        i += 1;
    }
    table[255] = 1.0;
    table
};

/// Hand slot index normalized by `INV_10`.
const HAND_SLOT_LUT: [f32; MAX_HANDS] = [
    0.0 * INV_10,
    1.0 * INV_10,
    2.0 * INV_10,
    3.0 * INV_10,
    4.0 * INV_10,
    5.0 * INV_10,
    6.0 * INV_10,
    7.0 * INV_10,
    8.0 * INV_10,
    9.0 * INV_10,
];

/// Precomputed history token templates indexed by `[usize::from(is_me)][kind.min(5)]` (768B in L1d).
static HISTORY_ROW_LUT: [[[f32; TOKEN_FEAT_DIM]; 6]; 2] = {
    let mut table = [[[0.0f32; TOKEN_FEAT_DIM]; 6]; 2];
    let mut side_i = 0;
    while side_i < 2 {
        let side = if side_i == 1 { 1.0 } else { -1.0 };
        let mut k = 0;
        while k < 6 {
            let mut row = [0.0f32; TOKEN_FEAT_DIM];
            row[0] = 1.0;
            row[1] = side;
            row[2] = (k as f32) * INV_5;
            if k >= 1 && k <= 5 {
                row[6 + (k - 1)] = 1.0;
            }
            table[side_i][k] = row;
            k += 1;
        }
        side_i += 1;
    }
    table
};

/// Branchless history token-ID namespace offset indexed by `entry.kind & 7`.
const HISTORY_ID_BASE: [i32; 8] = [0, 1500, 200, 1, 200, 0, 0, 0];

const ZERO_ROW: [f32; TOKEN_FEAT_DIM] = [0.0; TOKEN_FEAT_DIM];

/// Encode current perspective (`who = state.current_actor().unwrap_or(0)`) directly into pre-allocated slices.
#[inline]
pub fn encode_observation(
    reg: &Registry,
    state: &GameState,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let bits = legal_action_bits(reg, state);
    expand_bits_to_bool(bits, mask_out);
    encode_actor_features(reg, state, actor_out, token_ids_out);
    encode_critic_priv(reg, state, critic_priv_out);
}

/// Encode observation and write `f32` legal mask (`1.0`/`0.0`) directly for Burn tensor ingestion.
/// Returns the compact `u128` legal bitmask so callers can inspect `count_ones()` / legality in O(1).
#[inline]
pub fn encode_observation_f32_mask(
    reg: &Registry,
    state: &GameState,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = legal_action_bits(reg, state);
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features(reg, state, actor_out, token_ids_out);
    encode_critic_priv(reg, state, critic_priv_out);
    bits
}

/// Fast search-only encoder: omits `critic_priv_out` (unused by `forward_search` / Belief-PUCT).
#[inline]
pub fn encode_actor_f32_mask(
    reg: &Registry,
    state: &GameState,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = legal_action_bits(reg, state);
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features(reg, state, actor_out, token_ids_out);
    bits
}

#[inline(always)]
pub fn expand_bits_to_bool(bits: u128, out: &mut [bool; ACTION_SPACE_SIZE]) {
    let lo = bits as u64;
    let hi = (bits >> 64) as u64;
    for (i, slot) in out[..64].iter_mut().enumerate() {
        *slot = ((lo >> i) & 1) != 0;
    }
    for (i, slot) in out[64..].iter_mut().enumerate() {
        *slot = ((hi >> i) & 1) != 0;
    }
}

#[inline(always)]
pub fn expand_bits_to_f32(bits: u128, out: &mut [f32; ACTION_SPACE_SIZE]) {
    let lo = bits as u64;
    let hi = (bits >> 64) as u64;
    for (i, slot) in out[..64].iter_mut().enumerate() {
        *slot = ((lo >> i) & 1) as u32 as f32;
    }
    for (i, slot) in out[64..].iter_mut().enumerate() {
        *slot = ((hi >> i) & 1) as u32 as f32;
    }
}

#[inline]
fn encode_actor_features(
    reg: &Registry,
    state: &GameState,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
) {
    let me = state.current_actor().unwrap_or(0) as usize;
    let opp = me ^ 1;
    let p_me = &state.players[me];
    let p_opp = &state.players[opp];
    let is_full_reg = core::ptr::eq(reg.cards, FULL_REGISTRY.cards);

    // ---- 1. Global features [0..32] (all 32 floats written directly, zero memset) ----
    actor_out[0] = state.round as f32 * INV_15;
    actor_out[1] = (state.phase as u8) as f32 * INV_5;
    let w_idx: usize = match state.waiting {
        WaitingFor::InitHands { .. } => 0,
        WaitingFor::InitActive { .. } => 1,
        WaitingFor::Reroll { .. } => 2,
        WaitingFor::Action { .. } => 3,
        WaitingFor::DefeatedSwitch { .. } => 4,
        WaitingFor::GameOver => 5,
    };
    actor_out[2] = f32::from(u8::from(w_idx == 0));
    actor_out[3] = f32::from(u8::from(w_idx == 1));
    actor_out[4] = f32::from(u8::from(w_idx == 2));
    actor_out[5] = f32::from(u8::from(w_idx == 3));
    actor_out[6] = f32::from(u8::from(w_idx == 4));

    // My dice counts (8)
    for i in 0..8 {
        actor_out[7 + i] = p_me.dice.count_idx(i) as f32 * 0.125;
    }
    actor_out[15] = p_me.dice.total() as f32 * 0.0625;
    actor_out[16] = p_opp.dice.total() as f32 * 0.0625;
    actor_out[17] = p_me.hands.len() as f32 * INV_10;
    actor_out[18] = p_opp.hands.len() as f32 * INV_10;
    actor_out[19] = p_me.pile.len() as f32 * INV_30;
    actor_out[20] = p_opp.pile.len() as f32 * INV_30;
    actor_out[21] = f32::from(u8::from(p_me.declared_end));
    actor_out[22] = f32::from(u8::from(p_opp.declared_end));
    actor_out[23] = f32::from(u8::from(p_me.can_charged));
    actor_out[24] = f32::from(u8::from(p_me.legend_used));
    actor_out[25] = f32::from(u8::from(p_opp.legend_used));
    actor_out[26] = f32::from(u8::from(state.first_end_player == me as u8));
    actor_out[27] = f32::from(u8::from(state.first_end_player == opp as u8));
    actor_out[28] = p_me.alive_count() as f32 * INV_3;
    actor_out[29] = p_opp.alive_count() as f32 * INV_3;
    actor_out[30] = p_me.combat_statuses.len() as f32 * 0.125;
    actor_out[31] = p_opp.combat_statuses.len() as f32 * 0.125;

    // ---- 2. Entity Tokens (40 x 16) — tail-only zeroing avoids glibc memset@PLT ----
    encode_characters(reg, p_me, true, is_full_reg, actor_out, token_ids_out, 0);
    encode_characters(reg, p_opp, false, is_full_reg, actor_out, token_ids_out, 3);

    // 2c. My hands (tokens 6..16) — 1x 64B SIMD copy from FULL_CARD_ROW_LUT + 2 scalar patches
    let my_hands = p_me.hands.as_slice();
    for (h, hc) in my_hands.iter().enumerate() {
        let tok = 6 + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 200 + (hc.def_idx as i32);
        let dst = &mut actor_out[base..base + TOKEN_FEAT_DIM];
        if is_full_reg {
            dst.copy_from_slice(&FULL_CARD_ROW_LUT[hc.def_idx as usize].0);
        } else {
            dst.copy_from_slice(&compute_card_row_const(&reg.cards[hc.def_idx as usize]));
        }
        dst[7] = hc.cost_delta as f32 * INV_3;
        dst[8] = HAND_SLOT_LUT[h];
    }
    for h in my_hands.len()..MAX_HANDS {
        let tok = 6 + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }

    // 2d. My 4 summons (tokens 16..20) & Opp 4 summons (tokens 20..24)
    encode_summons(p_me, true, actor_out, token_ids_out, 16);
    encode_summons(p_opp, false, actor_out, token_ids_out, 20);

    // 2e. My 4 supports (tokens 24..28) & Opp 4 supports (tokens 28..32)
    encode_supports(p_me, true, actor_out, token_ids_out, 24);
    encode_supports(p_opp, false, actor_out, token_ids_out, 28);

    // 2f. Recent observable action history (tokens 32..40, newest first)
    encode_history(state, me as u8, actor_out, token_ids_out, 32);
}

#[inline]
fn encode_critic_priv(
    reg: &Registry,
    state: &GameState,
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
) {
    let opp = (state.current_actor().unwrap_or(0) as usize) ^ 1;
    let p_opp = &state.players[opp];
    let is_full_reg = core::ptr::eq(reg.cards, FULL_REGISTRY.cards);
    for (i, slot) in critic_priv_out.iter_mut().enumerate().take(8) {
        *slot = p_opp.dice.count_idx(i) as f32 * 0.125;
    }
    let opp_hands = p_opp.hands.as_slice();
    for (h, hc) in opp_hands.iter().enumerate() {
        let off = 8 + h * 4;
        if is_full_reg {
            critic_priv_out[off..off + 4]
                .copy_from_slice(&FULL_CARD_OPP_LUT[hc.def_idx as usize].0);
        } else {
            let cdef = &reg.cards[hc.def_idx as usize];
            critic_priv_out[off..off + 4].copy_from_slice(&[
                1.0,
                cdef.cost.total_dice() as f32 * INV_5,
                f32::from(u8::from(cdef.is_food)),
                f32::from(u8::from(cdef.is_fast)),
            ]);
        }
    }
    for h in opp_hands.len()..MAX_HANDS {
        let off = 8 + h * 4;
        critic_priv_out[off..off + 4].copy_from_slice(&[0.0; 4]);
    }
}

#[inline(always)]
fn encode_characters(
    reg: &Registry,
    p: &PlayerState,
    is_me: bool,
    is_full_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    for (c, ch) in p.characters.iter().enumerate() {
        let tok = start_tok + c;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 1 + (ch.def_idx as i32);
        let elem_f = if is_full_reg {
            FULL_CHAR_ELEM_LUT[ch.def_idx as usize]
        } else {
            (reg.characters[ch.def_idx as usize].element as u8) as f32 * 0.125
        };
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            f32::from(u8::from(ch.is_alive())),
            f32::from(u8::from(p.active_idx as usize == c)),
            ch.hp as f32 * INV_12,
            ch.max_hp as f32 * INV_12,
            ch.energy as f32 * INV_3,
            ch.max_energy as f32 * INV_3,
            elem_f,
            (ch.aura.table_idx() as f32) * INV_6,
            f32::from(u8::from(ch.satiated)),
            ch.statuses.len() as f32 * 0.125,
            c as f32 * 0.5,
            f32::from(u8::from(ch.weapon_idx != INVALID_DEF)),
            f32::from(u8::from(ch.artifact_idx != INVALID_DEF)),
            f32::from(u8::from(ch.talent_idx != INVALID_DEF)),
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
}

#[inline(always)]
fn encode_summons(
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let summons = p.summons.as_slice();
    for (s, sm) in summons.iter().enumerate() {
        let tok = start_tok + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 1000 + (sm.def_idx as i32);
        let mut row = ZERO_ROW;
        row[0] = 1.0;
        row[1] = side;
        row[2] = sm.usage as f32 * 0.25;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for s in summons.len()..MAX_SUMMONS {
        let tok = start_tok + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline(always)]
fn encode_supports(
    p: &PlayerState,
    is_me: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let supports = p.supports.as_slice();
    for (s, sp) in supports.iter().enumerate() {
        let tok = start_tok + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 200 + (sp.def_idx as i32);
        let mut row = ZERO_ROW;
        row[0] = 1.0;
        row[1] = side;
        row[2] = SUPPORT_USAGE_LUT[sp.usage as usize];
        row[3] = sp.counter as f32 * INV_3;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for s in supports.len()..MAX_SUPPORTS {
        let tok = start_tok + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

/// Cardsformer-style structural mechanic summary for fast generalization across all 640 cards.
#[inline]
pub fn encode_card_semantics(cdef: &CardDef, out: &mut [f32]) {
    let sem = compute_card_semantics_const(cdef);
    out[..7].copy_from_slice(&sem);
}

const fn compute_card_row_const(cdef: &CardDef) -> [f32; TOKEN_FEAT_DIM] {
    let sem = compute_card_semantics_const(cdef);
    [
        1.0,
        cdef.cost.total_dice() as f32 * INV_5,
        cdef.cost.aligned as f32 * INV_3,
        cdef.cost.void as f32 * INV_3,
        if cdef.is_fast { 1.0 } else { 0.0 },
        if cdef.is_food { 1.0 } else { 0.0 },
        (cdef.kind as u8) as f32 * INV_6,
        0.0, // patched with hc.cost_delta * INV_3
        0.0, // patched with HAND_SLOT_LUT[h]
        sem[0],
        sem[1],
        sem[2],
        sem[3],
        sem[4],
        sem[5],
        sem[6],
    ]
}

const fn compute_card_semantics_const(cdef: &CardDef) -> [f32; 7] {
    let mut dmg = 0i8;
    let mut heal = 0i8;
    let mut draw = 0u8;
    let mut resource = 0u8;
    let mut creates_entity = false;
    let mut i = 0;
    while i < cdef.play_ops.len() {
        match cdef.play_ops[i] {
            EffectOp::DamageActive { value, .. }
            | EffectOp::DamageOppNext { value, .. }
            | EffectOp::DamageOppStandby { value, .. } => {
                dmg = dmg.saturating_add(value);
            }
            EffectOp::HealTarget { value }
            | EffectOp::HealAllMy { value }
            | EffectOp::HealMostInjured { value } => {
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
                heal = heal.saturating_add(value);
            }
            EffectOp::CreateSummon { .. }
            | EffectOp::AddCombatStatus { .. }
            | EffectOp::AddOppCombatStatus { .. }
            | EffectOp::DamageSelfActive { .. }
            | EffectOp::AddCharStatus { .. }
            | EffectOp::TriggerSkill { .. }
            | EffectOp::SwitchNextMyChar
            | EffectOp::ForceSwitchOpp { .. }
            | EffectOp::ApplyAura { .. } => creates_entity = true,
            EffectOp::CreateHandCard { .. } => draw = draw.saturating_add(1),
            _ => {}
        }
        i += 1;
    }
    let mut has_ongoing = false;
    let mut j = 0;
    while j < cdef.ongoing_triggers.len() {
        if matches!(
            cdef.ongoing_triggers[j],
            TriggerKind::IncreaseDamage { .. }
                | TriggerKind::ReduceDamage { .. }
                | TriggerKind::ModifySwitch { .. }
                | TriggerKind::ModifyCardOrSkillCost { .. }
                | TriggerKind::RoundStartOps { .. }
                | TriggerKind::EndPhaseOps { .. }
                | TriggerKind::AfterSkillOps { .. }
                | TriggerKind::LibenCollect
        ) {
            has_ongoing = true;
            break;
        }
        j += 1;
    }
    [
        dmg as f32 * INV_5,
        heal as f32 * 0.25,
        draw as f32 * INV_3,
        resource as f32 * 0.25,
        if creates_entity { 1.0 } else { 0.0 },
        if has_ongoing { 1.0 } else { 0.0 },
        if cdef.is_legend { 1.0 } else { 0.0 },
    ]
}

#[inline(always)]
fn encode_history(
    state: &GameState,
    me: u8,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    start_tok: usize,
) {
    let hlen = (state.history_len as usize).min(MAX_HISTORY);
    for age in 0..hlen {
        let idx = (state.history_head as usize + MAX_HISTORY - 1 - age) & (MAX_HISTORY - 1);
        let entry = state.history[idx];
        let tok = start_tok + age;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        let is_me = entry.who == me;
        let k = (entry.kind as usize).min(5);
        // Opponent's tuned card is hidden in official rules -> zero information leak (branchless)
        let id_base = HISTORY_ID_BASE[k];
        let show_id = (entry.def_idx != INVALID_DEF)
            & (id_base != 0)
            & ((entry.kind != history_kind::ELEMENTAL_TUNING) | is_me);
        token_ids_out[tok] = if show_id {
            id_base + (entry.def_idx as i32)
        } else {
            0
        };
        let dst = &mut actor_out[base..base + TOKEN_FEAT_DIM];
        dst.copy_from_slice(&HISTORY_ROW_LUT[usize::from(is_me)][k]);
        dst[3] = (MAX_HISTORY - age) as f32 * 0.125;
        dst[4] = entry.round as f32 * INV_15;
        dst[5] = entry.meta as f32 * INV_5;
    }
    for age in hlen..MAX_HISTORY {
        let tok = start_tok + age;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{CORE_REGISTRY, DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE};
    use crate::engine::{new_game, step};
    use crate::rng::MinStdRng;
    use crate::state::GameConfig;

    #[test]
    fn encode_observation_and_f32_mask_are_bit_exact_and_finite() {
        let mut state = new_game(
            CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            99,
            GameConfig::default(),
        );
        let mut rng = MinStdRng::new(99);
        let mut a1 = [1.234f32; ACTOR_OBS_DIM];
        let mut t1 = [999i32; NUM_ENTITY_TOKENS];
        let mut c1 = [5.678f32; PRIVILEGED_DIM];
        let mut m_bool = [true; ACTION_SPACE_SIZE];

        let mut a2 = [-9.876f32; ACTOR_OBS_DIM];
        let mut t2 = [-777i32; NUM_ENTITY_TOKENS];
        let mut c2 = [-3.210f32; PRIVILEGED_DIM];
        let mut m_f32 = [-1.0f32; ACTION_SPACE_SIZE];

        for _ in 0..40 {
            if state.is_terminal() {
                break;
            }
            encode_observation(
                CORE_REGISTRY,
                &state,
                &mut a1,
                &mut t1,
                &mut c1,
                &mut m_bool,
            );
            let bits = encode_observation_f32_mask(
                CORE_REGISTRY,
                &state,
                &mut a2,
                &mut t2,
                &mut c2,
                &mut m_f32,
            );
            assert_eq!(a1, a2, "actor_obs mismatch even from dirty buffers");
            assert_eq!(t1, t2, "token_ids mismatch even from dirty buffers");
            assert_eq!(c1, c2, "critic_priv mismatch even from dirty buffers");
            assert!(a1.iter().all(|v| v.is_finite()));
            assert!(c1.iter().all(|v| v.is_finite()));
            for i in 0..ACTION_SPACE_SIZE {
                assert_eq!(m_f32[i], if m_bool[i] { 1.0 } else { 0.0 });
                assert_eq!(((bits >> i) & 1) != 0, m_bool[i]);
            }

            let valid: Vec<usize> = m_bool
                .iter()
                .enumerate()
                .filter_map(|(i, &ok)| ok.then_some(i))
                .collect();
            let chosen = valid[rng.next_bound(valid.len())];
            let is_choose = matches!(
                state.waiting,
                WaitingFor::InitActive { .. } | WaitingFor::DefeatedSwitch { .. }
            );
            let act = crate::action::Action::from_index(chosen, is_choose).unwrap();
            step(CORE_REGISTRY, &mut state, act);
        }
    }
}
