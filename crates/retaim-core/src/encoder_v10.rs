// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Opt-in `v10` Observation Encoder (`schema_version = 10`, Option S1a, `PRIVILEGED_DIM = 96`).
// Keeps `v9` (`encoder.rs`) 100.000% bit-identical for live `v9_final` serving and A/B controls.
//
// Fixes applied strictly under `V10`:
// - E1: Populates all 43 dead entity-element floats across 7 zones via `ENTITY_V10_META_LUT`
//       (unique play-skill elemental cost lane, else argmax `gts_bus_v10` prod/cons element).
// - E2: Normalizes `VAR_HINTICON` cleanly (`1..=9 -> val/10`, `0` and sentinel `>=10` -> `0.0`).
// - E5: Populates `critic_priv[20]` with shield-producing cards via `V10_PRODUCES_SHIELD`
//       (`gts_bus_v10` `prod[19] > 0.0` or `SHIELD`/`BARRIER` tag).
// - Strict binary `critic_priv[32..96]`: `[32..64]` `in_hand ∈ {0,1}`, `[64..96]` `in_pile ∈ {0,1}`
//       (eliminates `v9` `0.5/1.0` BCE conflation).
// - Option S1a: Trims `HISTORY` `14 -> 10` (`tok 85..95`) to expose 4 wire-safe standby burst-skill
//       tokens (`MY_STANDBY_BURSTS [81..83]`, `OPP_STANDBY_BURSTS [83..85]`, `is_legal=false`, H6).

use std::sync::LazyLock;

use crate::action::ACTION_SPACE_SIZE;
use crate::encoder::{
    ACTOR_OBS_DIM, BUS96_PRIO_FEAT, CHAR_ELEM_LUT, CHAR_EQUIP_SLOTS, EF_COST_MOD, EF_DMG_MOD,
    EF_END_PHASE, EF_FAST, EF_FOOD, EF_LEGEND, EF_SHIELD, ENTITY_PACKED_LUT, GLOBAL_FEAT_DIM,
    HISTORY_ID_BASE, INV_3, INV_5, INV_10, INV_12, INV_30, KIND_MASK, LF_ONGOING, LF_SWITCH_MOD,
    NIBBLE_F32_LUT, NUM_ENTITY_TOKENS, NUM_THREAT_BUCKETS, NUM_V2_CHARS, NUM_V2_ENTITIES,
    OPP_DECK_TOK_IDX, SKILL_PACKED_LUT, TOKEN_FEAT_DIM, ZERO_ROW, char_disp_energy,
    encode_actor_features_impl, entity_packed, expand_bits_to_f32, skill_packed, write_skill_token,
};
use crate::v2::defs::RegistryV2;
use crate::v2::game::GameV2;
use crate::v2::generated::registry::REGISTRY_V2;
use crate::v2::generated::vocab::ENTITY_VOCAB_ID;
use crate::v2::gts_bus::{GTS_BUS_DIM, build_gts_bus_v10_tables};
use crate::v2::rl::HistoryEntry;
use crate::v2::state::{GameStateV2, MAX_CHARS, PlayerStateV2};
use crate::v2::types::{INVALID_DEF, INVALID_SKILL, SkillKind, TriggerOn, tag_bit};

pub const V10_SCHEMA_VERSION: u8 = 10;
pub const V10_ACTOR_OBS_DIM: usize = ACTOR_OBS_DIM;
pub const V10_PRIVILEGED_DIM: usize = 96;
pub const V10_SAFETENSORS_DIMS_STR: &str = "2448,96,24,122,96,64";

pub const V10_STANDBY_BURSTS_LEN: usize = 2;
pub const V10_MY_STANDBY_BURSTS_TOK_START: usize = 81;
pub const V10_OPP_STANDBY_BURSTS_TOK_START: usize = 83;
pub const V10_HISTORY_TOK_START: usize = 85;
pub const V10_MAX_HISTORY: usize = 10;

const _: () = assert!(V10_MY_STANDBY_BURSTS_TOK_START + V10_STANDBY_BURSTS_LEN == 83);
const _: () =
    assert!(V10_OPP_STANDBY_BURSTS_TOK_START + V10_STANDBY_BURSTS_LEN == V10_HISTORY_TOK_START);
const _: () = assert!(V10_HISTORY_TOK_START + V10_MAX_HISTORY == OPP_DECK_TOK_IDX);
const _: () = assert!(OPP_DECK_TOK_IDX == 95);

const fn compute_v10_schema_hash() -> u64 {
    const TAG: &[u8] = b"retaim-v10-encoder-s1a-priv96-e1-e2-e5";
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut i = 0;
    while i < TAG.len() {
        h ^= TAG[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    let vals = [
        V10_SCHEMA_VERSION as u64,
        V10_ACTOR_OBS_DIM as u64,
        V10_PRIVILEGED_DIM as u64,
        V10_MY_STANDBY_BURSTS_TOK_START as u64,
        V10_OPP_STANDBY_BURSTS_TOK_START as u64,
        V10_HISTORY_TOK_START as u64,
        V10_MAX_HISTORY as u64,
    ];
    let mut j = 0;
    while j < vals.len() {
        let bytes = vals[j].to_le_bytes();
        let mut k = 0;
        while k < 8 {
            h ^= bytes[k] as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            k += 1;
        }
        j += 1;
    }
    h
}

/// Deterministic schema hash for `v10` Option S1a + `priv96` + `E1/E2/E5`.
pub const V10_SCHEMA_HASH: u64 = compute_v10_schema_hash();
const _: () = assert!(V10_SCHEMA_HASH != crate::generated_schema::SCHEMA_HASH);

/// Exact `[96, 3]` `(prio_side, zone_prio, fifo)` table for `v10` Option S1a (B2 fix).
pub const fn build_bus96_prio_feat_v10() -> [f32; NUM_ENTITY_TOKENS * 3] {
    let mut out = BUS96_PRIO_FEAT;
    const fn fill(
        out: &mut [f32; NUM_ENTITY_TOKENS * 3],
        start: usize,
        len: usize,
        side: f32,
        zone_prio: f32,
        fifo: bool,
    ) {
        let mut i = 0;
        while i < len {
            let base = (start + i) * 3;
            out[base] = side;
            out[base + 1] = zone_prio;
            out[base + 2] = if fifo && len > 1 {
                (i as f32) / ((len - 1) as f32)
            } else {
                0.0
            };
            i += 1;
        }
    }
    fill(
        &mut out,
        V10_MY_STANDBY_BURSTS_TOK_START,
        V10_STANDBY_BURSTS_LEN,
        1.0,
        0.9,
        true,
    );
    fill(
        &mut out,
        V10_OPP_STANDBY_BURSTS_TOK_START,
        V10_STANDBY_BURSTS_LEN,
        -1.0,
        0.85,
        true,
    );
    fill(
        &mut out,
        V10_HISTORY_TOK_START,
        V10_MAX_HISTORY,
        0.0,
        -0.2,
        true,
    );
    out
}

pub const BUS96_PRIO_FEAT_V10: [f32; NUM_ENTITY_TOKENS * 3] = build_bus96_prio_feat_v10();

const fn find_burst_skill_for_char_const(reg: &RegistryV2, def_idx: usize) -> u16 {
    let cdef = &reg.characters[def_idx];
    let mut i = 0;
    while i < cdef.declared_skills.len() {
        let si = cdef.declared_skills[i];
        let sk = &reg.skills[si as usize];
        if matches!(sk.trigger_on, TriggerOn::Initiative)
            && matches!(sk.skill_kind, SkillKind::Burst)
            && let Some(ic) = sk.init_cfg
            && !ic.hidden
        {
            return si;
        }
        i += 1;
    }
    INVALID_SKILL
}

static CHAR_BURST_SKILL_LUT: [u16; NUM_V2_CHARS] = {
    let mut table = [INVALID_SKILL; NUM_V2_CHARS];
    let mut i = 0;
    while i < NUM_V2_CHARS {
        table[i] = find_burst_skill_for_char_const(&REGISTRY_V2, i);
        i += 1;
    }
    table
};

/// `ENTITY_V10_META_LUT[def_idx]` bit 4: entity produces/grants a shield (`gts_bus_v10 prod[19]` or tag).
pub(crate) const V10_PRODUCES_SHIELD: u8 = 1 << 4;

fn unique_play_skill_elem(reg: &RegistryV2, def_idx: usize) -> u8 {
    let ed = &reg.entities[def_idx];
    if ed.play_skill == INVALID_SKILL {
        return 0;
    }
    let Some(ic) = reg.skills[ed.play_skill as usize].init_cfg else {
        return 0;
    };
    let mut found = 0u8;
    for (lane, &cnt) in ic.required_cost.counts.iter().enumerate().take(8).skip(1) {
        if cnt > 0 {
            if found != 0 {
                return 0;
            }
            found = lane as u8;
        }
    }
    found
}

fn argmax_elem_bus(slice: &[f32]) -> u8 {
    let mut best_e = 0u8;
    let mut best_v = 0.0f32;
    for (e, &v) in slice.iter().enumerate().take(7) {
        if v > best_v {
            best_v = v;
            best_e = (e + 1) as u8;
        }
    }
    best_e
}

static ENTITY_V10_META_LUT: LazyLock<[u8; NUM_V2_ENTITIES]> = LazyLock::new(|| {
    let (prod, cons) = build_gts_bus_v10_tables();
    let mut table = [0u8; NUM_V2_ENTITIES];
    for (def_idx, slot) in table.iter_mut().enumerate() {
        let ed = &REGISTRY_V2.entities[def_idx];
        let vid = ENTITY_VOCAB_ID.get(def_idx).copied().unwrap_or(0) as usize;
        let bus_off = vid * GTS_BUS_DIM;
        let p_row = if vid > 0 && bus_off + GTS_BUS_DIM <= prod.len() {
            Some(&prod[bus_off..bus_off + GTS_BUS_DIM])
        } else {
            None
        };
        let c_row = if vid > 0 && bus_off + GTS_BUS_DIM <= cons.len() {
            Some(&cons[bus_off..bus_off + GTS_BUS_DIM])
        } else {
            None
        };

        let mut elem = unique_play_skill_elem(&REGISTRY_V2, def_idx);
        if elem == 0
            && let Some(pr) = p_row
        {
            elem = argmax_elem_bus(pr);
        }
        if elem == 0
            && let Some(cr) = c_row
        {
            elem = argmax_elem_bus(cr);
        }
        let mut meta = elem & 0x0F;
        let produces_shield = (ed.tags & (tag_bit::SHIELD | tag_bit::BARRIER)) != 0
            || p_row.is_some_and(|pr| pr[19] > 0.0);
        if produces_shield {
            meta |= V10_PRODUCES_SHIELD;
        }
        *slot = meta;
    }
    table
});

/// Total L1d-resident LUT footprint for `v10` (inlines `HISTORY_ROW_LUT`, adds standby bursts +
/// `ENTITY_V10_META_LUT`), compile-time guarded `<= 21 KiB`.
pub const V10_TOTAL_LUT_BYTES: usize = core::mem::size_of_val(&ENTITY_PACKED_LUT)
    + core::mem::size_of_val(&SKILL_PACKED_LUT)
    + core::mem::size_of_val(&CHAR_ELEM_LUT)
    + core::mem::size_of_val(&NIBBLE_F32_LUT)
    + core::mem::size_of_val(&CHAR_BURST_SKILL_LUT)
    + NUM_V2_ENTITIES;

const _: () = assert!(V10_TOTAL_LUT_BYTES <= 21 * 1024);

#[inline(always)]
pub(crate) fn entity_v10_meta(reg: &RegistryV2, is_v2_reg: bool, def_idx: u16) -> u8 {
    if is_v2_reg {
        ENTITY_V10_META_LUT
            .get(def_idx as usize)
            .copied()
            .unwrap_or(0)
    } else {
        let ed = &reg.entities[def_idx as usize];
        let mut meta = unique_play_skill_elem(reg, def_idx as usize) & 0x0F;
        if (ed.tags & (tag_bit::SHIELD | tag_bit::BARRIER)) != 0 {
            meta |= V10_PRODUCES_SHIELD;
        }
        meta
    }
}

/// Encode up to 2 standby character burst-skill tokens (`is_legal = false` on both sides, H6).
/// Emits standby chars in ascending `slot 0..3` order; zeroes both slots during `InitActives`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_standby_bursts(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let Some(act_slot) = p.active_slot() else {
        for i in 0..V10_STANDBY_BURSTS_LEN {
            let tok = tok_start + i;
            token_ids_out[tok] = 0;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        }
        return;
    };

    let mut written = 0usize;
    for (slot, ch) in p.characters.iter().enumerate().take(MAX_CHARS) {
        if slot == act_slot || written >= V10_STANDBY_BURSTS_LEN {
            continue;
        }
        let valid_def = usize::from(ch.def_idx) < reg.characters.len();
        let sidx = if valid_def {
            if is_v2_reg {
                CHAR_BURST_SKILL_LUT[ch.def_idx as usize]
            } else {
                find_burst_skill_for_char_const(reg, ch.def_idx as usize)
            }
        } else {
            INVALID_SKILL
        };
        let tok = tok_start + written;
        // H6: `is_legal = false` on BOTH sides (zero opp-dice leak, wire-exact public state).
        let has_special_energy =
            valid_def && reg.characters[ch.def_idx as usize].special_energy_var != u8::MAX;
        write_skill_token(
            reg,
            sidx,
            slot,
            is_me,
            false,
            ch.alive,
            0,
            is_v2_reg,
            has_special_energy,
            actor_out,
            token_ids_out,
            tok,
        );
        if sidx != INVALID_SKILL {
            let (disp_energy, _) = char_disp_energy(reg, ch);
            let burst_energy_cost = ((skill_packed(reg, is_v2_reg, sidx) >> 3) & 0x7) as i32;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            actor_out[base + 21] = (slot as f32) * INV_3;
            actor_out[base + 22] =
                f32::from(u8::from(ch.alive && disp_energy >= burst_energy_cost));
            actor_out[base + 23] = (ch.hp as f32) * INV_12;
        }
        written += 1;
    }
    for i in written..V10_STANDBY_BURSTS_LEN {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

/// Inline history encoder for `v10` Option S1a (`V10_MAX_HISTORY = 10`, zero `HISTORY_ROW_LUT`).
#[inline]
pub(crate) fn encode_history_v10(
    history: &[HistoryEntry],
    me: u8,
    cur_round: u16,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let n = history.len().min(V10_MAX_HISTORY);
    for (i, h) in history[..n].iter().enumerate() {
        let tok = tok_start + i;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        let side = if h.actor == me { 1.0 } else { -1.0 };
        let k = usize::from(h.kind.min(5));
        let mut row = ZERO_ROW;
        row[0] = 1.0;
        row[1] = side;
        row[2] = (k as f32) * INV_5;
        if (1..=5).contains(&k) {
            row[6 + (k - 1)] = 1.0;
        }
        row[3] = if h.kind == crate::v2::rl::history_kind::PLAY_CARD {
            0.0
        } else {
            (h.param as f32) * 0.25
        };
        row[4] = (h.dice_spent as f32) * INV_5;
        row[5] = (i as f32) * INV_10;
        row[11] = (cur_round.saturating_sub(u16::from(h.round)).min(8) as f32) * 0.125;
        row[12] = ((h.meta & HistoryEntry::META_DICE_REM_MASK).min(16) as f32) * 0.0625;
        row[13] = f32::from(u8::from((h.meta & HistoryEntry::META_CAUSED_KO) != 0));
        row[14] = f32::from(u8::from(
            (h.meta & HistoryEntry::META_OPP_DECLARED_END) != 0,
        ));
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
        let id_base = HISTORY_ID_BASE[(h.kind & 7) as usize];
        let masked_opp_tune =
            h.kind == crate::v2::rl::history_kind::ELEMENTAL_TUNING && h.actor != me;
        token_ids_out[tok] = if !masked_opp_tune && id_base != 0 && h.def_idx != INVALID_DEF {
            id_base + i32::from(h.def_idx)
        } else {
            0
        };
    }
    for i in n..V10_MAX_HISTORY {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

/// Public actor feature encoder for `v10` Option S1a (`V10_ACTOR_OBS_DIM = 2448`).
#[inline]
pub fn encode_actor_features_v10(
    reg: &RegistryV2,
    state: &GameStateV2,
    history: &[HistoryEntry],
    legal_bits: u128,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
) {
    encode_actor_features_impl::<true>(
        reg,
        state,
        history,
        legal_bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
}

/// Privileged opponent encoder for `v10` (`V10_PRIVILEGED_DIM = 96`):
/// - `[0..32]` continuous dice + opp hand/pile summary (`[20]` includes `V10_PRODUCES_SHIELD`, E5)
/// - `[32..64]` strict binary `{0.0, 1.0}` threat buckets present in opp hand
/// - `[64..96]` strict binary `{0.0, 1.0}` threat buckets present in opp pile
#[inline]
pub fn encode_critic_priv_v10(
    reg: &RegistryV2,
    state: &GameStateV2,
    critic_priv_out: &mut [f32; V10_PRIVILEGED_DIM],
) {
    critic_priv_out.fill(0.0);
    let opp = (state.current_actor().unwrap_or(0) as usize) ^ 1;
    let p_opp = &state.players[opp];
    let is_v2_reg = core::ptr::eq(reg.entities, REGISTRY_V2.entities);

    for (i, slot) in critic_priv_out.iter_mut().enumerate().take(7) {
        *slot = p_opp.dice.count_lane(i + 1) as f32 * 0.25;
    }
    critic_priv_out[7] = p_opp.dice.count_lane(0) as f32 * 0.25;

    let mut cost_hist = [0u8; 4];
    let mut type_cnt = [0u8; 6];
    let mut mech_cnt = [0u8; 6];
    for hc in p_opp.hands.as_slice() {
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let v10_meta = entity_v10_meta(reg, is_v2_reg, hc.def_idx);
        let eff_cost = usize::from(pk[0].min(3));
        cost_hist[eff_cost] += 1;

        match pk[4] & KIND_MASK {
            1 => type_cnt[0] += 1,
            5 => type_cnt[1] += 1,
            _ => type_cnt[2] += 1,
        }
        let flags = pk[3];
        if (flags & EF_FOOD) != 0 {
            type_cnt[3] += 1;
        }
        if (flags & EF_FAST) != 0 {
            type_cnt[4] += 1;
        }
        if (flags & EF_LEGEND) != 0 {
            type_cnt[5] += 1;
        }
        if (flags & EF_END_PHASE) != 0 {
            mech_cnt[0] += 1;
        }
        if (flags & EF_COST_MOD) != 0 {
            mech_cnt[1] += 1;
        }
        if (flags & EF_SHIELD) != 0 || (v10_meta & V10_PRODUCES_SHIELD) != 0 {
            mech_cnt[2] += 1;
        }
        if (flags & EF_DMG_MOD) != 0 {
            mech_cnt[3] += 1;
        }
        if (pk[6] & LF_SWITCH_MOD) != 0 {
            mech_cnt[4] += 1;
        }
        if (pk[6] & LF_ONGOING) != 0 {
            mech_cnt[5] += 1;
        }

        let bucket = pk[7] as usize;
        if bucket < NUM_THREAT_BUCKETS {
            critic_priv_out[32 + bucket] = 1.0;
        }
    }

    for i in 0..4 {
        critic_priv_out[8 + i] = cost_hist[i] as f32 * 0.25;
    }
    for i in 0..6 {
        critic_priv_out[12 + i] = type_cnt[i] as f32 * 0.25;
    }
    for i in 0..6 {
        critic_priv_out[18 + i] = mech_cnt[i] as f32 * 0.25;
    }

    let pile = p_opp.pile.as_slice();
    let plen = pile.len();
    if plen > 0 {
        let mut sum_cost = 0u32;
        let mut p_event = 0u32;
        let mut p_supp = 0u32;
        let mut p_equip = 0u32;
        let mut p_food = 0u32;
        let mut p_fast = 0u32;
        let mut p_ongoing = 0u32;
        for pc in pile {
            let pk = entity_packed(reg, is_v2_reg, pc.def_idx);
            sum_cost += u32::from(pk[0]);
            match pk[4] & KIND_MASK {
                1 => p_event += 1,
                5 => p_supp += 1,
                _ => p_equip += 1,
            }
            if (pk[3] & EF_FOOD) != 0 {
                p_food += 1;
            }
            if (pk[3] & EF_FAST) != 0 {
                p_fast += 1;
            }
            if (pk[6] & LF_ONGOING) != 0 {
                p_ongoing += 1;
            }
            let bucket = pk[7] as usize;
            if bucket < NUM_THREAT_BUCKETS {
                critic_priv_out[64 + bucket] = 1.0;
            }
        }
        let inv_n = 1.0 / (plen as f32);
        critic_priv_out[24] = plen as f32 * INV_30;
        critic_priv_out[25] = (sum_cost as f32) * inv_n * INV_3;
        critic_priv_out[26] = (p_event as f32) * inv_n;
        critic_priv_out[27] = (p_supp as f32) * inv_n;
        critic_priv_out[28] = (p_equip as f32) * inv_n;
        critic_priv_out[29] = (p_food as f32) * inv_n;
        critic_priv_out[30] = (p_fast as f32) * inv_n;
        critic_priv_out[31] = (p_ongoing as f32) * inv_n;
    }
}

/// Encode `v10` actor observation + `f32` action mask using a precomputed `legal_action_bits`
/// mask (skips privileged critic encoding for fast search/actor-only inference).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn encode_actor_f32_mask_with_bits_v10(
    reg: &RegistryV2,
    game: &GameV2,
    bits: u128,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features_v10(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    bits
}

/// Encode `v10` observation using a precomputed `legal_action_bits` mask.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn encode_observation_f32_mask_with_bits_v10(
    reg: &RegistryV2,
    game: &GameV2,
    bits: u128,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; V10_PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features_v10(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    encode_critic_priv_v10(reg, &game.state, critic_priv_out);
    bits
}

/// Encode `v10` observation and compute `legal_action_bits`.
#[inline]
pub fn encode_observation_f32_mask_v10(
    reg: &RegistryV2,
    game: &GameV2,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; V10_PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = game.legal_action_bits(reg);
    encode_observation_f32_mask_with_bits_v10(
        reg,
        game,
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        critic_priv_out,
        mask_out_f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck_pool::DeckPool;
    use crate::encoder::{
        MY_HANDS_TOK_START, MY_SUMMONS_TOK_START, OPP_CHARS_TOK_START, PRIVILEGED_DIM,
        SKILL_ID_BASE, encode_actor_features, encode_observation_f32_mask,
    };
    use crate::v2::generated::meta::VAR_HINTICON;
    use crate::v2::state::{CardInst, GameConfigV2, SummonInst, WaitingV2};
    use crate::v2::types::{EntryStatusKind, PhaseKind, Uid};

    #[test]
    fn v10_lut_budget_and_all_157_chars_have_burst_skill() {
        const { assert!(V10_TOTAL_LUT_BYTES <= 21 * 1024) };
        assert_eq!(V10_TOTAL_LUT_BYTES, 21_189);
        let missing = (0..NUM_V2_CHARS)
            .filter(|&i| CHAR_BURST_SKILL_LUT[i] == INVALID_SKILL)
            .count();
        assert_eq!(missing, 0, "all 157 chars must map to a Burst skill");

        // Verify BUS96_PRIO_FEAT_V10 B2 layout.
        assert_eq!(
            &BUS96_PRIO_FEAT_V10[0..V10_MY_STANDBY_BURSTS_TOK_START * 3],
            &BUS96_PRIO_FEAT[0..V10_MY_STANDBY_BURSTS_TOK_START * 3]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT_V10
                [V10_MY_STANDBY_BURSTS_TOK_START * 3..(V10_MY_STANDBY_BURSTS_TOK_START + 1) * 3],
            &[1.0, 0.9, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT_V10
                [V10_OPP_STANDBY_BURSTS_TOK_START * 3..(V10_OPP_STANDBY_BURSTS_TOK_START + 1) * 3],
            &[-1.0, 0.85, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT_V10[V10_HISTORY_TOK_START * 3..(V10_HISTORY_TOK_START + 1) * 3],
            &[0.0, -0.2, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT_V10[OPP_DECK_TOK_IDX * 3..(OPP_DECK_TOK_IDX + 1) * 3],
            &BUS96_PRIO_FEAT[OPP_DECK_TOK_IDX * 3..(OPP_DECK_TOK_IDX + 1) * 3]
        );
    }

    #[test]
    fn v10_fixes_e1_e2_e5_and_strict_binary_priv96() {
        let reg = &REGISTRY_V2;
        let pool = DeckPool::builtin_meta();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game = GameV2::new_game(
            reg,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            42,
        )
        .unwrap();

        // E1: verify non-zero element metadata across entities.
        let elem_nz = (0..NUM_V2_ENTITIES)
            .filter(|&i| (ENTITY_V10_META_LUT[i] & 0x0F) != 0)
            .count();
        assert!(
            elem_nz > 100,
            "expected E1 populated entities, got {elem_nz}"
        );

        // E2: summon with VAR_HINTICON = 100 sentinel -> 0.0 in v10, 8.0 in v9.
        let (hint_def, hint_slot) = reg
            .entities
            .iter()
            .enumerate()
            .find_map(|(di, ed)| {
                let sl = ed
                    .var_configs
                    .iter()
                    .position(|vc| vc.var_id == VAR_HINTICON)?;
                if ed.kind == crate::v2::types::EntityKind::Summon {
                    Some((di as u16, sl))
                } else {
                    None
                }
            })
            .expect("summon with VAR_HINTICON exists");
        let mut vars = [0i32; 4];
        if hint_slot < vars.len() {
            vars[hint_slot] = 100;
        }
        game.state.players[0].summons.clear();
        game.state.players[0].summons.push(SummonInst {
            uid: Uid(901),
            def_idx: hint_def,
            entry_status: EntryStatusKind::Settled,
            vars,
        });

        // E5: shield-producing card in opponent hand (e.g., Lotus Flower Crisp 333003 or any V10_PRODUCES_SHIELD card).
        let shield_def = (0..NUM_V2_ENTITIES)
            .find(|&di| {
                let ed = &reg.entities[di];
                (ed.flags & crate::v2::defs::ent_flag::DECK_LEGAL) != 0
                    && (ENTITY_V10_META_LUT[di] & V10_PRODUCES_SHIELD) != 0
                    && (ENTITY_PACKED_LUT[di][3] & EF_SHIELD) == 0
            })
            .expect("deck-legal shield-producing card exists") as u16;
        game.state.players[1].hands.clear();
        game.state.players[1].hands.push(CardInst {
            uid: Uid(902),
            def_idx: shield_def,
            entry_status: EntryStatusKind::Settled,
            not_initial: false,
            uninit_vars: false,
            is_revealed: false,
            vars: [0; 4],
        });

        let mut a9 = [0.0f32; ACTOR_OBS_DIM];
        let mut t9 = [0i32; NUM_ENTITY_TOKENS];
        let mut e9 = [0i32; CHAR_EQUIP_SLOTS];
        let mut p9 = [0.0f32; PRIVILEGED_DIM];
        let mut m9 = [0.0f32; ACTION_SPACE_SIZE];
        encode_observation_f32_mask(reg, &game, &mut a9, &mut t9, &mut e9, &mut p9, &mut m9);

        let mut a10 = [0.0f32; ACTOR_OBS_DIM];
        let mut t10 = [0i32; NUM_ENTITY_TOKENS];
        let mut e10 = [0i32; CHAR_EQUIP_SLOTS];
        let mut p10 = [0.0f32; V10_PRIVILEGED_DIM];
        let mut m10 = [0.0f32; ACTION_SPACE_SIZE];
        encode_observation_f32_mask_v10(
            reg, &game, &mut a10, &mut t10, &mut e10, &mut p10, &mut m10,
        );

        let summ_base = GLOBAL_FEAT_DIM + MY_SUMMONS_TOK_START * TOKEN_FEAT_DIM;
        assert_eq!(a9[summ_base + 11], 8.0);
        assert_eq!(a10[summ_base + 11], 0.0);
        assert_eq!(p9[20], 0.0);
        assert!(p10[20] > 0.0, "E5 must populate critic_priv[20]");

        for &v in &p10[32..96] {
            assert!(v == 0.0 || v == 1.0, "v10 priv[32..96] must be binary: {v}");
        }
        assert!(p10[64..96].contains(&1.0));
        assert!(a10.iter().all(|v| v.is_finite()));
        assert!(p10.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn v10_standby_bursts_wire_safe_and_init_actives_zero() {
        let reg = &REGISTRY_V2;
        let pool = DeckPool::builtin_meta();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game = GameV2::new_game(
            reg,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            99,
        )
        .unwrap();

        // During InitActives (active_slot == None), standby burst tokens must be zero.
        game.state.players[0].active_char_uid = Uid::NONE;
        game.state.players[1].active_char_uid = Uid::NONE;
        let mut a = [0.0f32; ACTOR_OBS_DIM];
        let mut t = [0i32; NUM_ENTITY_TOKENS];
        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features_v10(reg, &game.state, &[], 0, &mut a, &mut t, &mut eq);
        assert_eq!(
            &t[V10_MY_STANDBY_BURSTS_TOK_START..V10_HISTORY_TOK_START],
            &[0, 0, 0, 0]
        );

        // Once active chars are set, standby slots emit ascending slots with is_legal=false on both sides.
        let mut game = GameV2::new_game(
            reg,
            [1101, 1103, 1501],
            &d0.cards,
            [1201, 1401, 1601],
            &d1.cards,
            GameConfigV2::default(),
            99,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[1].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].characters[2].energy = game.state.players[1].characters[2].max_energy;
        let bits = game.legal_action_bits(reg);
        encode_actor_features_v10(reg, &game.state, &[], bits, &mut a, &mut t, &mut eq);

        let exp_me_0 = SKILL_ID_BASE
            + i32::from(CHAR_BURST_SKILL_LUT[game.state.players[0].characters[0].def_idx as usize]);
        let exp_me_1 = SKILL_ID_BASE
            + i32::from(CHAR_BURST_SKILL_LUT[game.state.players[0].characters[2].def_idx as usize]);
        assert_eq!(t[V10_MY_STANDBY_BURSTS_TOK_START], exp_me_0);
        assert_eq!(t[V10_MY_STANDBY_BURSTS_TOK_START + 1], exp_me_1);

        let opp_tok1 = V10_OPP_STANDBY_BURSTS_TOK_START + 1;
        let opp_base1 = GLOBAL_FEAT_DIM + opp_tok1 * TOKEN_FEAT_DIM;
        assert_eq!(
            a[opp_base1 + 4],
            0.0,
            "H6: opp standby burst is_legal must be 0"
        );
        assert_eq!(
            a[GLOBAL_FEAT_DIM + V10_MY_STANDBY_BURSTS_TOK_START * TOKEN_FEAT_DIM + 4],
            0.0
        );
        assert!((a[opp_base1 + 21] - 2.0 * INV_3).abs() < 1e-6);
        assert_eq!(
            a[opp_base1 + 22],
            1.0,
            "full energy standby char must report ready"
        );
    }

    #[test]
    fn hidden_info_mutation_fuzz_is_bit_identical_v10() {
        let reg = &REGISTRY_V2;
        let pool = DeckPool::builtin_meta();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut g1 = GameV2::new_game(
            reg,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            777,
        )
        .unwrap();
        g1.state.phase = PhaseKind::Action;
        g1.state.waiting = WaitingV2::Action { who: 0 };
        g1.state.players[0].active_char_uid = g1.state.players[0].characters[0].uid;
        g1.state.players[1].active_char_uid = g1.state.players[1].characters[0].uid;
        for c in g1.state.players[1].hands.as_mut_slice() {
            c.is_revealed = false;
        }
        let mut g2 = g1;
        let alt_def = reg.find_entity(332004).unwrap();
        if let Some(hc) = g2.state.players[1].hands.as_mut_slice().first_mut() {
            hc.def_idx = alt_def;
            hc.not_initial = !hc.not_initial;
        }
        if let Some(pc) = g2.state.players[1].pile.as_mut_slice().first_mut() {
            pc.def_idx = alt_def;
        }
        // Opponent dice elements are hidden during Action phase while total dice count is public.
        g1.state.players[1].dice = crate::v2::state::DicePoolV2::EMPTY;
        g1.state.players[1]
            .dice
            .add(crate::v2::types::DiceKind::Pyro, 8);
        g2.state.players[1].dice = crate::v2::state::DicePoolV2::EMPTY;
        g2.state.players[1]
            .dice
            .add(crate::v2::types::DiceKind::OmniOrAligned, 8);
        g2.state.extensions.non_initial_played[1].clear();
        let _ = g2.state.extensions.non_initial_played[1].push(alt_def);

        let bits = g1.legal_action_bits(reg);
        let (mut a1, mut t1, mut eq1) = (
            [0.0f32; ACTOR_OBS_DIM],
            [0i32; NUM_ENTITY_TOKENS],
            [0i32; CHAR_EQUIP_SLOTS],
        );
        let (mut a2, mut t2, mut eq2) = (
            [0.0f32; ACTOR_OBS_DIM],
            [0i32; NUM_ENTITY_TOKENS],
            [0i32; CHAR_EQUIP_SLOTS],
        );
        encode_actor_features_v10(
            reg,
            &g1.state,
            g1.history.as_slice(),
            bits,
            &mut a1,
            &mut t1,
            &mut eq1,
        );
        encode_actor_features_v10(
            reg,
            &g2.state,
            g2.history.as_slice(),
            bits,
            &mut a2,
            &mut t2,
            &mut eq2,
        );
        for i in 0..ACTOR_OBS_DIM {
            assert_eq!(
                a1[i].to_bits(),
                a2[i].to_bits(),
                "v10 leak at actor_obs[{i}]"
            );
        }
        assert_eq!(t1, t2);
        assert_eq!(eq1, eq2);
    }

    #[test]
    fn v9_encoder_remains_bit_identical_on_unaffected_zones() {
        let reg = &REGISTRY_V2;
        let pool = DeckPool::builtin_meta();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game = GameV2::new_game(
            reg,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            1234,
        )
        .unwrap();
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        let bits = game.legal_action_bits(reg);
        let (mut a9, mut t9, mut eq9) = (
            [0.0f32; ACTOR_OBS_DIM],
            [0i32; NUM_ENTITY_TOKENS],
            [0i32; CHAR_EQUIP_SLOTS],
        );
        let (mut a10, mut t10, mut eq10) = (
            [0.0f32; ACTOR_OBS_DIM],
            [0i32; NUM_ENTITY_TOKENS],
            [0i32; CHAR_EQUIP_SLOTS],
        );
        encode_actor_features(reg, &game.state, &[], bits, &mut a9, &mut t9, &mut eq9);
        encode_actor_features_v10(reg, &game.state, &[], bits, &mut a10, &mut t10, &mut eq10);

        // Globals [0..144], chars [0..6], active skills [16..21], CLS/deck/register [29..32], and OPP_DECK [95] match bit-for-bit.
        assert_eq!(&a9[..GLOBAL_FEAT_DIM], &a10[..GLOBAL_FEAT_DIM]);
        assert_eq!(eq9, eq10);
        let c_end = GLOBAL_FEAT_DIM + MY_HANDS_TOK_START * TOKEN_FEAT_DIM;
        assert_eq!(&a9[GLOBAL_FEAT_DIM..c_end], &a10[GLOBAL_FEAT_DIM..c_end]);
        assert_eq!(&t9[..MY_HANDS_TOK_START], &t10[..MY_HANDS_TOK_START]);
        assert_eq!(
            &t9[OPP_CHARS_TOK_START..MY_HANDS_TOK_START],
            &t10[OPP_CHARS_TOK_START..MY_HANDS_TOK_START]
        );
        let od_base = GLOBAL_FEAT_DIM + OPP_DECK_TOK_IDX * TOKEN_FEAT_DIM;
        assert_eq!(
            &a9[od_base..od_base + TOKEN_FEAT_DIM],
            &a10[od_base..od_base + TOKEN_FEAT_DIM]
        );
    }

    #[test]
    fn v10_suppresses_gain_energy_on_special_energy_and_technique_while_v9_stays_unchanged() {
        let reg = &REGISTRY_V2;
        let skirk_ci = reg.find_char(1116).expect("Skirk 1116");
        let mavuika_ci = reg.find_char(1315).expect("Mavuika 1315");
        let ganyu_ci = reg.find_char(1101).expect("Ganyu 1101");
        let mut p0 = PlayerStateV2::default();
        p0.characters[0].def_idx = skirk_ci;
        p0.characters[0].alive = true;
        p0.characters[0].uid = crate::v2::types::Uid(1);
        p0.characters[1].def_idx = mavuika_ci;
        p0.characters[1].alive = true;
        p0.characters[1].uid = crate::v2::types::Uid(2);
        p0.characters[2].def_idx = ganyu_ci;
        p0.characters[2].alive = true;
        p0.characters[2].uid = crate::v2::types::Uid(3);
        p0.active_char_uid = p0.characters[0].uid;

        let mut p1 = PlayerStateV2::default();
        p1.characters[0].def_idx = mavuika_ci;
        p1.characters[0].alive = true;
        p1.characters[0].uid = crate::v2::types::Uid(4);
        p1.active_char_uid = p1.characters[0].uid;

        let mut state = GameStateV2 {
            players: [p0, p1],
            current_turn: 0,
            waiting: crate::v2::state::WaitingV2::Action { who: 0 },
            ..GameStateV2::default()
        };
        let (mut a9, mut t9, mut eq9) = (
            [0.0f32; ACTOR_OBS_DIM],
            [0i32; NUM_ENTITY_TOKENS],
            [0i32; CHAR_EQUIP_SLOTS],
        );
        let (mut a10, mut t10, mut eq10) = (
            [0.0f32; ACTOR_OBS_DIM],
            [0i32; NUM_ENTITY_TOKENS],
            [0i32; CHAR_EQUIP_SLOTS],
        );
        encode_actor_features(reg, &state, &[], 0, &mut a9, &mut t9, &mut eq9);
        encode_actor_features_v10(reg, &state, &[], 0, &mut a10, &mut t10, &mut eq10);
        // Skirk 11161/11162: v9 preserves legacy SKF_GAIN_ENERGY=1; v10 suppresses to 0.
        for s in 0..2 {
            let off = GLOBAL_FEAT_DIM
                + (crate::encoder::ACTIVE_SKILLS_TOK_START + s) * TOKEN_FEAT_DIM
                + 9;
            assert_eq!(a9[off], 1.0, "v9 parity must preserve Skirk slot {s}");
            assert_eq!(
                a10[off], 0.0,
                "v10 must suppress SpecialEnergy gain_energy slot {s}"
            );
            let opp_off = GLOBAL_FEAT_DIM
                + (crate::encoder::OPP_ACTIVE_SKILLS_TOK_START + s) * TOKEN_FEAT_DIM
                + 9;
            assert_eq!(
                a9[opp_off], 1.0,
                "v9 parity must preserve Mavuika opp slot {s}"
            );
            assert_eq!(a10[opp_off], 0.0, "v10 must suppress Mavuika opp slot {s}");
        }
        // Standard character Ganyu 11011/11012 keeps SKF_GAIN_ENERGY=1 in v10.
        state.players[0].active_char_uid = state.players[0].characters[2].uid;
        encode_actor_features_v10(reg, &state, &[], 0, &mut a10, &mut t10, &mut eq10);
        for s in 0..2 {
            let off = GLOBAL_FEAT_DIM
                + (crate::encoder::ACTIVE_SKILLS_TOK_START + s) * TOKEN_FEAT_DIM
                + 9;
            assert_eq!(a10[off], 1.0, "v10 must keep Ganyu slot {s} gain_energy=1");
        }
    }
}
