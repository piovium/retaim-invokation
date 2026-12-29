// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Python-only `v12` Lossless Observation Encoder (`Core-32 + Context-96 = 128`,
// `GLOBAL_FEAT_DIM_V12 = 148`, `ACTOR_OBS_DIM_V12 = 3220`) for Probe `12.3`.
//
// Keeps `encoder.rs` (`v9`) and `encoder_v10.rs` (`v10`) 100.000% bit-identical.
// Zero Burn/Metal changes until Probe `12.3` clears the `AGENTS.md §7.2` gate.
//
// Exact `Context-96` layout (`89` active + `7` `RESERVED` zero-masked):
//   `  0.. 32`: `Core-32` (reuses `encoder_v10` / `encoder.rs` helpers + v12 plumbing)
//   ` 32.. 37`: `SELECT_CANDS[5]` (never reads `SelectCard.kind`)
//   ` 37.. 41`: `MY_SUMMONS[4]`
//   ` 41.. 45`: `OPP_SUPPORTS[4]` (hides `d1/d2` for opp!)
//   ` 45.. 50`: `OPP_ACTIVE_SKILLS[5]` (4 innate + slot-4 Technique `usage` row `21`, no opp-dice leak)
//   ` 50.. 58`: `MY_COMBAT_STATUS[8]` (`VAR_NOUSAGEEFFECT` -> row `16`)
//   ` 58.. 66`: `OPP_COMBAT_STATUS[8]` (`VAR_NOUSAGEEFFECT` -> row `16`)
//   ` 66.. 74`: `MY_CHAR_STATUS[8]` (widened `6 -> 8`)
//   ` 74.. 82`: `OPP_CHAR_STATUS[8]` (widened `6 -> 8`)
//   ` 82.. 92`: `OPP_KNOWN_HAND[10]` (widened `4 -> 10`, strictly `is_revealed == true`, zero vars)
//   ` 92.. 94`: `MY_STANDBY_BURSTS[2]` (`is_legal = false`)
//   ` 94.. 96`: `OPP_STANDBY_BURSTS[2]` (`is_legal = false`)
//   ` 96..120`: `HISTORY[24]` (reads all available up to 24; `HistoryBuf` widens separately)
//   `120..121`: `OPP_DECK[1]` (strictly public: pile len & `legend_used`)
//   `121..128`: `RESERVED[7]` (`ctx_present = 0.0`, token_id = 0)

use crate::action::ACTION_SPACE_SIZE;
use crate::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CORE_TOKENS, ENTITY_ID_BASE, GLOBAL_FEAT_DIM, HISTORY_ID_BASE,
    INV_3, INV_5, INV_6, INV_10, MAX_ENCODED_HANDS, MAX_ENCODED_STATUSES_PER_SIDE,
    MAX_OPP_ACTIVE_SKILLS, MAX_SELECT_CANDS, NUM_ENTITY_TOKENS, OPP_DECK_TOK_IDX, TOKEN_FEAT_DIM,
    ZERO_ROW, entity_packed, expand_bits_to_f32, write_skill_token,
};
use crate::encoder_v10::{
    V10_MY_STANDBY_BURSTS_TOK_START, V10_OPP_STANDBY_BURSTS_TOK_START, V10_STANDBY_BURSTS_LEN,
    V10_TOTAL_LUT_BYTES, encode_actor_features_v10, entity_v10_meta,
};
use crate::v2::defs::{EntityDefV2, RegistryV2};
use crate::v2::game::GameV2;
use crate::v2::generated::meta::{
    VAR_ATK, VAR_CARDPLAYED, VAR_COUNT, VAR_D1, VAR_D2, VAR_DAMAGEVALUE, VAR_DRAWNCARD, VAR_EFFECT,
    VAR_EXTRAMAXHEALTH, VAR_FEROCITY, VAR_HEALEDPTS, VAR_HINTICON, VAR_NOUSAGEEFFECT,
    VAR_PLAYEDCARD, VAR_SHIELD, VAR_SUMMONS, VAR_SUPPORTS, VAR_USAGE, VAR_USAGEPERROUND,
    VAR_USAGEPERROUND1, VAR_USAGEPERROUND2,
};
use crate::v2::generated::registry::REGISTRY_V2;
use crate::v2::rl::{HistoryEntry, history_kind};
use crate::v2::state::{
    GameStateV2, MAX_CHARS, MAX_SUMMONS, MAX_SUPPORTS, PlayerStateV2, WaitingV2,
};
use crate::v2::types::{EntityKind, INVALID_DEF, INVALID_SKILL, TriggerOn, tag_bit};

pub const V12_SCHEMA_VERSION: u8 = 12;
pub const V12_GLOBAL_FEAT_DIM: usize = 148;
pub const V12_CORE_TOKENS: usize = CORE_TOKENS; // 32
pub const V12_CONTEXT_TOKENS: usize = 96;
pub const V12_NUM_ENTITY_TOKENS: usize = V12_CORE_TOKENS + V12_CONTEXT_TOKENS; // 128
pub const V12_TOKEN_FEAT_DIM: usize = TOKEN_FEAT_DIM; // 24
pub const V12_ACTOR_OBS_DIM: usize =
    V12_GLOBAL_FEAT_DIM + V12_NUM_ENTITY_TOKENS * V12_TOKEN_FEAT_DIM; // 3220
pub const V12_PRIVILEGED_DIM: usize = 96;
pub const V12_SAFETENSORS_DIMS_STR: &str = "3220,128,24,122,96,64";

pub const V12_SELECT_CANDS_TOK_START: usize = 32;
pub const V12_MY_SUMMONS_TOK_START: usize = 37;
pub const V12_OPP_SUPPORTS_TOK_START: usize = 41;
pub const V12_OPP_ACTIVE_SKILLS_TOK_START: usize = 45;
pub const V12_OPP_ACTIVE_SKILLS_LEN: usize = 5;
pub const V12_MY_COMBAT_STATUS_TOK_START: usize = 50;
pub const V12_OPP_COMBAT_STATUS_TOK_START: usize = 58;
pub const V12_MY_CHAR_STATUS_TOK_START: usize = 66;
pub const V12_OPP_CHAR_STATUS_TOK_START: usize = 74;
pub const V12_MAX_CHAR_ENTITIES_PER_SIDE: usize = 8;
pub const V12_OPP_KNOWN_HAND_TOK_START: usize = 82;
pub const V12_MAX_OPP_KNOWN_HAND: usize = 10;
pub const V12_MY_STANDBY_BURSTS_TOK_START: usize = 92;
pub const V12_OPP_STANDBY_BURSTS_TOK_START: usize = 94;
pub const V12_HISTORY_TOK_START: usize = 96;
pub const V12_MAX_HISTORY: usize = 24;
pub const V12_OPP_DECK_TOK_IDX: usize = 120;
pub const V12_RESERVED_TOK_START: usize = 121;
pub const V12_RESERVED_TOK_LEN: usize = 7;

/// 0-token container capacities (`my_pile_bag_fc` -> tok 30 multiset, `opp_played_bag_fc` -> tok 120 dedup set).
pub const V12_MY_PILE_BAG_SLOTS: usize = 40;
pub const V12_OPP_PLAYED_BAG_SLOTS: usize = 32;

/// `v12` reuses `encoder.rs` / `encoder_v10.rs` LUTs with zero extra large static tables.
/// Note: `BUS128_PRIO_FEAT_V12` (`128 * 3 * 4 = 1,536 B`) is excluded from `V12_TOTAL_LUT_BYTES`
/// (`21,189 B`) as a model-side const, matching the `encoder.rs` / `BUS96_PRIO_FEAT` convention.
pub const V12_TOTAL_LUT_BYTES: usize = V10_TOTAL_LUT_BYTES;

const _: () = assert!(V12_ACTOR_OBS_DIM == 3220);
const _: () = assert!(V12_TOTAL_LUT_BYTES <= 21 * 1024);
const _: () = assert!(V12_SELECT_CANDS_TOK_START + MAX_SELECT_CANDS == V12_MY_SUMMONS_TOK_START);
const _: () = assert!(V12_MY_SUMMONS_TOK_START + MAX_SUMMONS == V12_OPP_SUPPORTS_TOK_START);
const _: () = assert!(V12_OPP_SUPPORTS_TOK_START + MAX_SUPPORTS == V12_OPP_ACTIVE_SKILLS_TOK_START);
const _: () = assert!(
    V12_OPP_ACTIVE_SKILLS_TOK_START + V12_OPP_ACTIVE_SKILLS_LEN == V12_MY_COMBAT_STATUS_TOK_START
);
const _: () = assert!(
    V12_MY_COMBAT_STATUS_TOK_START + MAX_ENCODED_STATUSES_PER_SIDE
        == V12_OPP_COMBAT_STATUS_TOK_START
);
const _: () = assert!(
    V12_OPP_COMBAT_STATUS_TOK_START + MAX_ENCODED_STATUSES_PER_SIDE == V12_MY_CHAR_STATUS_TOK_START
);
const _: () = assert!(
    V12_MY_CHAR_STATUS_TOK_START + V12_MAX_CHAR_ENTITIES_PER_SIDE == V12_OPP_CHAR_STATUS_TOK_START
);
const _: () = assert!(
    V12_OPP_CHAR_STATUS_TOK_START + V12_MAX_CHAR_ENTITIES_PER_SIDE == V12_OPP_KNOWN_HAND_TOK_START
);
const _: () = assert!(
    V12_OPP_KNOWN_HAND_TOK_START + V12_MAX_OPP_KNOWN_HAND == V12_MY_STANDBY_BURSTS_TOK_START
);
const _: () = assert!(
    V12_MY_STANDBY_BURSTS_TOK_START + V10_STANDBY_BURSTS_LEN == V12_OPP_STANDBY_BURSTS_TOK_START
);
const _: () =
    assert!(V12_OPP_STANDBY_BURSTS_TOK_START + V10_STANDBY_BURSTS_LEN == V12_HISTORY_TOK_START);
const _: () = assert!(V12_HISTORY_TOK_START + V12_MAX_HISTORY == V12_OPP_DECK_TOK_IDX);
const _: () = assert!(V12_OPP_DECK_TOK_IDX + 1 == V12_RESERVED_TOK_START);
const _: () = assert!(V12_RESERVED_TOK_START + V12_RESERVED_TOK_LEN == V12_NUM_ENTITY_TOKENS);

// Local copies of private 1-byte bitfield constants from `encoder.rs` (zero behavioral drift).
const INV_11: f32 = 1.0 / 11.0;
const INV_24: f32 = 1.0 / 24.0;
const EF_FAST: u8 = 1 << 0;
const EF_FOOD: u8 = 1 << 1;
const EF_LEGEND: u8 = 1 << 2;
const EF_SHIELD: u8 = 1 << 3;
const EF_END_PHASE: u8 = 1 << 4;
const EF_COST_MOD: u8 = 1 << 5;
const EF_DMG_MOD: u8 = 1 << 6;
const EF_NIGHTSOUL: u8 = 1 << 7;
const LF_AFTER_SKILL: u8 = 1 << 0;
const LF_DISABLE_SKILL: u8 = 1 << 2;
const LF_PREPARED_SKILL: u8 = 1 << 3;
const LF_ONGOING: u8 = 1 << 4;
const KIND_MASK: u8 = 0x0F;
const BANK_SHIFT: u8 = 4;
const PK8_IS_ZERO_VAR_STATIC_EQUIP: u8 = 1 << 0;

const fn compute_v12_schema_hash() -> u64 {
    const TAG: &[u8] = b"retaim-v12-encoder-ctx96-g148-bags-mull14-sub15";
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut i = 0;
    while i < TAG.len() {
        h ^= TAG[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    let vals = [
        V12_SCHEMA_VERSION as u64,
        V12_GLOBAL_FEAT_DIM as u64,
        V12_CORE_TOKENS as u64,
        V12_CONTEXT_TOKENS as u64,
        V12_ACTOR_OBS_DIM as u64,
        V12_MAX_CHAR_ENTITIES_PER_SIDE as u64,
        V12_MAX_OPP_KNOWN_HAND as u64,
        V12_MAX_HISTORY as u64,
        V12_OPP_DECK_TOK_IDX as u64,
        V12_MY_PILE_BAG_SLOTS as u64,
        V12_OPP_PLAYED_BAG_SLOTS as u64,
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

pub const V12_SCHEMA_HASH: u64 = compute_v12_schema_hash();
const _: () = assert!(V12_SCHEMA_HASH != crate::generated_schema::SCHEMA_HASH);
const _: () = assert!(V12_SCHEMA_HASH != crate::encoder_v10::V10_SCHEMA_HASH);

/// Deterministic `[128, 3]` `(prio_side, zone_prio, fifo)` table for `FullBus128Pass`.
pub const fn build_bus128_prio_feat_v12() -> [f32; V12_NUM_ENTITY_TOKENS * 3] {
    let mut out = [0.0f32; V12_NUM_ENTITY_TOKENS * 3];
    const fn fill(
        out: &mut [f32; V12_NUM_ENTITY_TOKENS * 3],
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
    fill(&mut out, 0, 3, 1.0, 1.0, true); // MY_CHARS
    fill(&mut out, 3, 3, -1.0, 1.0, true); // OPP_CHARS
    fill(&mut out, 6, 10, 1.0, 0.3, true); // MY_HANDS
    fill(&mut out, 16, 5, 1.0, 0.9, true); // MY_ACTIVE_SKILLS
    fill(&mut out, 21, 4, 1.0, 0.6, true); // MY_SUPPORTS
    fill(&mut out, 25, 4, -1.0, 0.5, true); // OPP_SUMMONS
    fill(&mut out, 29, 1, 0.0, 0.0, false); // GLOBAL_CLS
    fill(&mut out, 30, 1, 1.0, 0.1, false); // MY_DECK
    fill(&mut out, 31, 1, 0.0, 0.0, false); // REGISTER
    fill(
        &mut out,
        V12_SELECT_CANDS_TOK_START,
        MAX_SELECT_CANDS,
        1.0,
        0.2,
        true,
    );
    fill(
        &mut out,
        V12_MY_SUMMONS_TOK_START,
        MAX_SUMMONS,
        1.0,
        0.5,
        true,
    );
    fill(
        &mut out,
        V12_OPP_SUPPORTS_TOK_START,
        MAX_SUPPORTS,
        -1.0,
        0.6,
        true,
    );
    fill(
        &mut out,
        V12_OPP_ACTIVE_SKILLS_TOK_START,
        V12_OPP_ACTIVE_SKILLS_LEN,
        -1.0,
        0.85,
        true,
    );
    fill(
        &mut out,
        V12_MY_COMBAT_STATUS_TOK_START,
        MAX_ENCODED_STATUSES_PER_SIDE,
        1.0,
        0.75,
        true,
    );
    fill(
        &mut out,
        V12_OPP_COMBAT_STATUS_TOK_START,
        MAX_ENCODED_STATUSES_PER_SIDE,
        -1.0,
        0.75,
        true,
    );
    fill(
        &mut out,
        V12_MY_CHAR_STATUS_TOK_START,
        V12_MAX_CHAR_ENTITIES_PER_SIDE,
        1.0,
        0.7,
        true,
    );
    fill(
        &mut out,
        V12_OPP_CHAR_STATUS_TOK_START,
        V12_MAX_CHAR_ENTITIES_PER_SIDE,
        -1.0,
        0.7,
        true,
    );
    fill(
        &mut out,
        V12_OPP_KNOWN_HAND_TOK_START,
        V12_MAX_OPP_KNOWN_HAND,
        -1.0,
        0.25,
        true,
    );
    fill(
        &mut out,
        V12_MY_STANDBY_BURSTS_TOK_START,
        V10_STANDBY_BURSTS_LEN,
        1.0,
        0.9,
        true,
    );
    fill(
        &mut out,
        V12_OPP_STANDBY_BURSTS_TOK_START,
        V10_STANDBY_BURSTS_LEN,
        -1.0,
        0.85,
        true,
    );
    fill(
        &mut out,
        V12_HISTORY_TOK_START,
        V12_MAX_HISTORY,
        0.0,
        -0.2,
        true,
    );
    fill(&mut out, V12_OPP_DECK_TOK_IDX, 1, -1.0, 0.1, false);
    // V12_RESERVED_TOK_START..128 stay 0.0
    out
}

pub const BUS128_PRIO_FEAT_V12: [f32; V12_NUM_ENTITY_TOKENS * 3] = build_bus128_prio_feat_v12();

#[inline(always)]
fn norm_var(v: i32) -> f32 {
    (v.clamp(-32, 32) as f32) * 0.25
}

#[inline(always)]
fn bit_f32(flags: u8, mask: u8) -> f32 {
    f32::from(u8::from((flags & mask) != 0))
}

#[inline(always)]
fn find_var_value(ed: &EntityDefV2, vars: &[i32], target_var_id: u8) -> Option<i32> {
    for (slot, vc) in ed.var_configs.iter().enumerate() {
        if vc.var_id == target_var_id {
            return vars.get(slot).copied();
        }
    }
    None
}

#[inline(always)]
fn wire_safe_entity_vars_v12(
    ed: &EntityDefV2,
    vars: &[i32],
    vis_slot: u8,
) -> (f32, f32, f32, f32, f32) {
    let vis = if vis_slot != 255 {
        norm_var(vars.get(vis_slot as usize).copied().unwrap_or(0))
    } else {
        0.0
    };
    let mut has_upr = 0.0f32;
    let mut hint_icon = 0.0f32;
    let mut primary = (u8::MAX, 0.0f32);
    let mut secondary = (u8::MAX, 0.0f32);
    for (slot, vc) in ed.var_configs.iter().enumerate() {
        let Some(&val) = vars.get(slot) else {
            break;
        };
        let prio = match vc.var_id {
            VAR_USAGEPERROUND | VAR_USAGEPERROUND1 | VAR_USAGEPERROUND2 => {
                if val > 0 {
                    has_upr = 1.0;
                }
                continue;
            }
            VAR_HINTICON => {
                hint_icon = if (1..=9).contains(&val) {
                    (val as f32) * INV_10
                } else {
                    0.0
                };
                continue;
            }
            VAR_EFFECT | VAR_FEROCITY | VAR_DAMAGEVALUE | VAR_ATK
                if usize::from(vis_slot) != slot =>
            {
                0u8
            }
            VAR_SUPPORTS | VAR_PLAYEDCARD | VAR_CARDPLAYED | VAR_DRAWNCARD | VAR_COUNT
            | VAR_SUMMONS
                if usize::from(vis_slot) != slot =>
            {
                1u8
            }
            VAR_EXTRAMAXHEALTH | VAR_HEALEDPTS | VAR_SHIELD if usize::from(vis_slot) != slot => 2u8,
            _ => continue,
        };
        let nv = norm_var(val);
        if prio < primary.0 {
            secondary = primary;
            primary = (prio, nv);
        } else if prio < secondary.0 {
            secondary = (prio, nv);
        }
    }
    (vis, has_upr, hint_icon, primary.1, secondary.1)
}

#[inline(always)]
fn read_active_technique_usage(reg: &RegistryV2, p: &PlayerStateV2) -> (u16, f32) {
    let Some(act_slot) = p.active_slot() else {
        return (INVALID_SKILL, 0.0);
    };
    let act = &p.characters[act_slot];
    for ce in act.entities.as_slice() {
        let ed = &reg.entities[ce.def_idx as usize];
        if ed.technique_skill != INVALID_SKILL {
            let usage = find_var_value(ed, &ce.vars, VAR_USAGE)
                .or_else(|| {
                    if ed.visible_var != 255 {
                        find_var_value(ed, &ce.vars, ed.visible_var)
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            return (ed.technique_skill, norm_var(usage));
        }
    }
    (INVALID_SKILL, 0.0)
}

/// Wire-exact own remaining pile bag multiset formula:
/// `initial_pile_defs - initial_seen_defs + live_generated_in_my_pile`.
/// Uses saturating subtraction per `def_idx` so generated cards NEVER subtract from
/// `initial_pile_defs`. Output is sorted ascending for permutation invariance.
#[inline]
pub fn encode_my_pile_bag_ids_wire_exact(
    initial_pile_defs: &[u16],
    initial_seen_defs: &[u16],
    live_generated_in_my_pile: &[u16],
    out: &mut [i32; V12_MY_PILE_BAG_SLOTS],
) {
    out.fill(0);
    let mut init_rem: [u16; V12_MY_PILE_BAG_SLOTS] = [INVALID_DEF; V12_MY_PILE_BAG_SLOTS];
    let mut init_len = initial_pile_defs.len().min(init_rem.len());
    init_rem[..init_len].copy_from_slice(&initial_pile_defs[..init_len]);
    for &seen in initial_seen_defs {
        if let Some(pos) = init_rem[..init_len].iter().position(|&d| d == seen) {
            init_len -= 1;
            init_rem.swap(pos, init_len);
        }
    }
    let mut n = 0usize;
    for &d in &init_rem[..init_len] {
        if d != INVALID_DEF && n < V12_MY_PILE_BAG_SLOTS {
            out[n] = ENTITY_ID_BASE + i32::from(d);
            n += 1;
        }
    }
    for &d in live_generated_in_my_pile {
        if d != INVALID_DEF && n < V12_MY_PILE_BAG_SLOTS {
            out[n] = ENTITY_ID_BASE + i32::from(d);
            n += 1;
        }
    }
    out[..n].sort_unstable();
}

/// Encode own remaining pile bag IDs directly from `GameV2` (`p_me.pile`).
/// Matches `encoder.rs:1166-1174` (own pile only; zero opponent peek; sorted ascending).
#[inline]
pub fn encode_my_pile_bag_ids(game: &GameV2, out: &mut [i32; V12_MY_PILE_BAG_SLOTS]) {
    out.fill(0);
    let me = usize::from(game.state.current_actor().unwrap_or(0) & 1);
    let pile = game.state.players[me].pile.as_slice();
    let mut n = 0usize;
    for pc in pile {
        if pc.def_idx != INVALID_DEF && n < V12_MY_PILE_BAG_SLOTS {
            out[n] = ENTITY_ID_BASE + i32::from(pc.def_idx);
            n += 1;
        }
    }
    out[..n].sort_unstable();
}

/// Encode strictly public opponent played-card IDs from an explicit public play slice
/// (deduplicated set when sourced from `encode_opp_played_bag_ids_from_state`, sorted ascending,
/// zero hidden-info leak).
#[inline]
pub fn encode_opp_played_bag_ids_from_defs(
    played_defs: &[u16],
    out: &mut [i32; V12_OPP_PLAYED_BAG_SLOTS],
) {
    out.fill(0);
    let mut n = 0usize;
    for &d in played_defs {
        if d != INVALID_DEF && n < V12_OPP_PLAYED_BAG_SLOTS {
            out[n] = ENTITY_ID_BASE + i32::from(d);
            n += 1;
        }
    }
    out[..n].sort_unstable();
}

/// Encode strictly public opponent played-card **deduplicated set** (cap `32`, NOT a multiset)
/// from `GameV2` + `history`. Includes publicly played stolen cards; excludes hidden discards.
/// Reads ONLY wire-public `ext.card_played[opp]` and `history_kind::PLAY_CARD` entries by `opp`.
/// NEVER reads `non_initial_played[opp]`, `removed_entities`, or `ELEMENTAL_TUNING` def IDs.
#[inline]
pub fn encode_opp_played_bag_ids(game: &GameV2, out: &mut [i32; V12_OPP_PLAYED_BAG_SLOTS]) {
    encode_opp_played_bag_ids_from_state(&game.state, game.history.as_slice(), out);
}

/// Encode strictly public opponent played-card **deduplicated set** (cap `32`, NOT a multiset;
/// includes publicly played stolen cards, zero hidden-info leak) from `GameStateV2` + `history`.
#[inline]
pub fn encode_opp_played_bag_ids_from_state(
    state: &GameStateV2,
    history: &[HistoryEntry],
    out: &mut [i32; V12_OPP_PLAYED_BAG_SLOTS],
) {
    out.fill(0);
    let me = state.current_actor().unwrap_or(0) & 1;
    let opp = me ^ 1;
    let mut defs = [INVALID_DEF; V12_OPP_PLAYED_BAG_SLOTS];
    let mut n = 0usize;
    for &d in state.extensions.card_played[usize::from(opp)].as_slice() {
        if d != INVALID_DEF && !defs[..n].contains(&d) && n < V12_OPP_PLAYED_BAG_SLOTS {
            defs[n] = d;
            n += 1;
        }
    }
    for h in history {
        if h.actor == opp
            && h.kind == history_kind::PLAY_CARD
            && h.def_idx != INVALID_DEF
            && !defs[..n].contains(&h.def_idx)
            && n < V12_OPP_PLAYED_BAG_SLOTS
        {
            defs[n] = h.def_idx;
            n += 1;
        }
    }
    encode_opp_played_bag_ids_from_defs(&defs[..n], out);
}

#[inline]
fn copy_v10_tok(
    v10_actor: &[f32; ACTOR_OBS_DIM],
    v10_ids: &[i32; NUM_ENTITY_TOKENS],
    v10_tok: usize,
    v12_actor: &mut [f32; V12_ACTOR_OBS_DIM],
    v12_ids: &mut [i32; V12_NUM_ENTITY_TOKENS],
    v12_tok: usize,
) {
    let src = GLOBAL_FEAT_DIM + v10_tok * TOKEN_FEAT_DIM;
    let dst = V12_GLOBAL_FEAT_DIM + v12_tok * V12_TOKEN_FEAT_DIM;
    v12_actor[dst..dst + TOKEN_FEAT_DIM].copy_from_slice(&v10_actor[src..src + TOKEN_FEAT_DIM]);
    v12_ids[v12_tok] = v10_ids[v10_tok];
}

#[inline]
fn write_v12_skill_token(
    reg: &RegistryV2,
    sidx: u16,
    slot_idx: usize,
    is_me: bool,
    is_alive: bool,
    usage_norm: f32,
    is_v2_reg: bool,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    tok: usize,
) {
    if sidx == INVALID_SKILL {
        token_ids_out[tok] = 0;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        return;
    }
    let mut tmp_actor = [0.0f32; ACTOR_OBS_DIM];
    let mut tmp_ids = [0i32; NUM_ENTITY_TOKENS];
    write_skill_token(
        reg,
        sidx,
        slot_idx,
        is_me,
        false, // never leak opp dice affordability
        is_alive,
        0,
        is_v2_reg,
        true, // suppress SKF_GAIN_ENERGY on Technique
        &mut tmp_actor,
        &mut tmp_ids,
        0,
    );
    let src = GLOBAL_FEAT_DIM;
    let dst = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
    actor_out[dst..dst + V12_TOKEN_FEAT_DIM].copy_from_slice(&tmp_actor[src..src + TOKEN_FEAT_DIM]);
    actor_out[dst + 21] = usage_norm;
    token_ids_out[tok] = tmp_ids[0];
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_char_statuses_v12(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    char_equip_ids: &[i32; CHAR_EQUIP_SLOTS],
    char_tok_base: usize,
    tok_start: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let act_slot = p.active_slot().unwrap_or(0);
    let slot_order = [
        act_slot,
        (act_slot + 1) % MAX_CHARS,
        (act_slot + 2) % MAX_CHARS,
    ];
    let mut written = 0usize;
    'outer: for equip_pass in [false, true] {
        for s in slot_order {
            let ch = &p.characters[s];
            let is_act = f32::from(u8::from(ch.uid == p.active_char_uid && ch.uid.is_some()));
            let eq_base = (char_tok_base + s) * 4;
            for (ent_idx, ce) in ch.entities.as_slice().iter().enumerate() {
                let ed = &reg.entities[ce.def_idx as usize];
                let is_eq = ed.kind == EntityKind::Equipment;
                if is_eq != equip_pass {
                    continue;
                }
                let pk = entity_packed(reg, is_v2_reg, ce.def_idx);
                if equip_pass {
                    let eq_id = ENTITY_ID_BASE + i32::from(ce.def_idx);
                    if (pk[8] & PK8_IS_ZERO_VAR_STATIC_EQUIP) != 0
                        && char_equip_ids[eq_base..eq_base + 4].contains(&eq_id)
                    {
                        continue;
                    }
                }
                if written >= V12_MAX_CHAR_ENTITIES_PER_SIDE {
                    break 'outer;
                }
                let tok = tok_start + written;
                let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
                token_ids_out[tok] = ENTITY_ID_BASE + i32::from(ce.def_idx);
                let (vis, has_upr, hint_icon, desc_counter, desc_secondary) =
                    wire_safe_entity_vars_v12(ed, &ce.vars, pk[9]);
                let no_usage_eff = find_var_value(ed, &ce.vars, VAR_NOUSAGEEFFECT)
                    .map_or(0.0, |v| f32::from(u8::from(v > 0)));
                let row: [f32; V12_TOKEN_FEAT_DIM] = [
                    1.0,
                    side,
                    vis,
                    bit_f32(pk[3], EF_SHIELD),
                    bit_f32(pk[3], EF_DMG_MOD),
                    bit_f32(pk[3], EF_COST_MOD),
                    bit_f32(pk[3], EF_END_PHASE),
                    bit_f32(pk[3], EF_NIGHTSOUL),
                    bit_f32(pk[6], LF_DISABLE_SKILL),
                    bit_f32(pk[6], LF_PREPARED_SKILL),
                    bit_f32(pk[6], LF_AFTER_SKILL),
                    (s as f32) * INV_3,
                    is_act,
                    has_upr,
                    (ent_idx as f32) * INV_11,
                    f32::from(u8::from(is_eq)),
                    hint_icon,
                    desc_counter,
                    desc_secondary,
                    no_usage_eff,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ];
                actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&row);
                written += 1;
            }
        }
    }
    for i in written..V12_MAX_CHAR_ENTITIES_PER_SIDE {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_opp_known_hand_v12(
    reg: &RegistryV2,
    p_opp: &PlayerStateV2,
    cur_round: u16,
    hand_entered_round: &[u8; crate::v2::state::MAX_HANDS],
    is_v2_reg: bool,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let mut written = 0usize;
    for (h, hc) in p_opp.hands.as_slice().iter().enumerate() {
        // Strictly public revealed cards only; NEVER read hand `vars` or `not_initial`.
        if !hc.is_revealed || usize::from(hc.def_idx) >= reg.entities.len() {
            continue;
        }
        if written >= V12_MAX_OPP_KNOWN_HAND {
            break;
        }
        let tok = tok_start + written;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(hc.def_idx);
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let flags = pk[3];
        let kind_bucket = pk[4] & KIND_MASK;
        let bank = (pk[4] >> BANK_SHIFT) & 0x07;
        let lf = pk[6];
        let elem = f32::from(entity_v10_meta(reg, is_v2_reg, hc.def_idx) & 0x0F) * 0.125;
        let row: [f32; V12_TOKEN_FEAT_DIM] = [
            1.0,
            -1.0,
            pk[0] as f32 * INV_5,
            pk[1] as f32 * INV_3,
            pk[2] as f32 * INV_3,
            bit_f32(flags, EF_FAST),
            bit_f32(flags, EF_FOOD),
            kind_bucket as f32 * INV_6,
            (h as f32) * INV_10,
            elem,
            bit_f32(flags, EF_LEGEND),
            bit_f32(flags, EF_COST_MOD),
            bit_f32(flags, EF_DMG_MOD),
            bit_f32(flags, EF_SHIELD),
            f32::from(u8::from(bank == crate::v2::defs::target_bank::MY_CHARS)),
            f32::from(u8::from(bank == crate::v2::defs::target_bank::OPP_CHARS)),
            f32::from(u8::from(bank == crate::v2::defs::target_bank::MY_SUPPORTS)),
            f32::from(u8::from(bank == crate::v2::defs::target_bank::MY_SUMMONS)),
            f32::from(u8::from(bank == crate::v2::defs::target_bank::OPP_SUMMONS)),
            bit_f32(flags, EF_END_PHASE),
            bit_f32(lf, LF_ONGOING),
            (cur_round
                .saturating_sub(u16::from(
                    hand_entered_round[h.min(crate::v2::state::MAX_HANDS - 1)],
                ))
                .min(8) as f32)
                * 0.125,
            0.0,
            0.0,
        ];
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&row);
        written += 1;
    }
    for i in written..V12_MAX_OPP_KNOWN_HAND {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
fn encode_history_v12(
    history: &[HistoryEntry],
    me: u8,
    cur_round: u16,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let n = history.len().min(V12_MAX_HISTORY);
    for (i, h) in history[..n].iter().enumerate() {
        let tok = tok_start + i;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        let side = if h.actor == me { 1.0 } else { -1.0 };
        let k = usize::from(h.kind.min(5));
        let mut row = ZERO_ROW;
        row[0] = 1.0;
        row[1] = side;
        row[2] = (k as f32) * INV_5;
        if (1..=5).contains(&k) {
            row[6 + (k - 1)] = 1.0;
        }
        row[3] = if h.kind == history_kind::PLAY_CARD {
            0.0
        } else {
            (h.param as f32) * 0.25
        };
        row[4] = (h.dice_spent as f32) * INV_5;
        row[5] = (i as f32) * INV_24;
        row[11] = (cur_round.saturating_sub(u16::from(h.round)).min(8) as f32) * 0.125;
        row[12] = ((h.meta & HistoryEntry::META_DICE_REM_MASK).min(16) as f32) * 0.0625;
        row[13] = f32::from(u8::from((h.meta & HistoryEntry::META_CAUSED_KO) != 0));
        row[14] = f32::from(u8::from(
            (h.meta & HistoryEntry::META_OPP_DECLARED_END) != 0,
        ));
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&row);
        let id_base = HISTORY_ID_BASE[(h.kind & 7) as usize];
        let masked_opp_tune = h.kind == history_kind::ELEMENTAL_TUNING && h.actor != me;
        token_ids_out[tok] = if !masked_opp_tune && id_base != 0 && h.def_idx != INVALID_DEF {
            id_base + i32::from(h.def_idx)
        } else {
            0
        };
    }
    for i in n..V12_MAX_HISTORY {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

/// Public actor feature encoder for `v12` (`Core-32 + Context-96`, `V12_ACTOR_OBS_DIM = 3220`).
#[inline]
pub fn encode_actor_features_v12(
    reg: &RegistryV2,
    state: &GameStateV2,
    history: &[HistoryEntry],
    legal_bits: u128,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
) {
    let me = usize::from(state.current_actor().unwrap_or(0) & 1);
    let opp = me ^ 1;
    let p_me = &state.players[me];
    let p_opp = &state.players[opp];
    let is_v2_reg = core::ptr::eq(reg.entities, REGISTRY_V2.entities);

    // 1. Reuse `v10` encoder for globals [0..144] and shared tokens (zero LUT duplication).
    let mut v10_actor = [0.0f32; ACTOR_OBS_DIM];
    let mut v10_ids = [0i32; NUM_ENTITY_TOKENS];
    encode_actor_features_v10(
        reg,
        state,
        history,
        legal_bits,
        &mut v10_actor,
        &mut v10_ids,
        char_equip_ids_out,
    );

    // Copy globals [0..144]
    actor_out[..GLOBAL_FEAT_DIM].copy_from_slice(&v10_actor[..GLOBAL_FEAT_DIM]);

    // 4 new v12 global flags [144..148]
    let has_adv_spot = p_me
        .supports
        .iter()
        .any(|sp| (reg.entities[sp.def_idx as usize].tags & tag_bit::ADVENTURE_SPOT) != 0);
    // Explicitly heuristic (never reads `SelectCard.kind`!): true when selecting a card with 4 adventureSpot supports.
    let select_will_fizzle_heuristic = matches!(state.waiting, WaitingV2::SelectCard { .. })
        && p_me.supports.len() == MAX_SUPPORTS
        && p_me
            .supports
            .iter()
            .all(|sp| (reg.entities[sp.def_idx as usize].tags & tag_bit::ADVENTURE_SPOT) != 0);
    let mull_hand_len_norm = if matches!(state.waiting, WaitingV2::SwitchHands { .. }) {
        (p_me.hands.len().min(MAX_ENCODED_HANDS) as f32) * INV_10
    } else {
        0.0
    };
    actor_out[144] = f32::from(u8::from(p_opp.pile.is_empty()));
    actor_out[145] = f32::from(u8::from(has_adv_spot));
    actor_out[146] = f32::from(u8::from(select_will_fizzle_heuristic));
    actor_out[147] = mull_hand_len_norm;

    // 2. Copy Core-32 [0..32]
    actor_out[V12_GLOBAL_FEAT_DIM..V12_GLOBAL_FEAT_DIM + V12_CORE_TOKENS * V12_TOKEN_FEAT_DIM]
        .copy_from_slice(
            &v10_actor[GLOBAL_FEAT_DIM..GLOBAL_FEAT_DIM + V12_CORE_TOKENS * TOKEN_FEAT_DIM],
        );
    token_ids_out[..V12_CORE_TOKENS].copy_from_slice(&v10_ids[..V12_CORE_TOKENS]);

    // Plumbing: own Technique slot-4 `usage` in row[21] (tok 20)
    let (my_tech_sidx, my_tech_usage) = read_active_technique_usage(reg, p_me);
    if my_tech_sidx != INVALID_SKILL {
        let base = V12_GLOBAL_FEAT_DIM + 20 * V12_TOKEN_FEAT_DIM;
        actor_out[base + 21] = my_tech_usage;
    }

    // 3. Shared context slices: SELECT_CANDS[5], MY_SUMMONS[4], OPP_SUPPORTS[4], MY/OPP_COMBAT_STATUS[8],
    //    OPP_ACTIVE_SKILLS[0..4], MY/OPP_STANDBY_BURSTS[2], OPP_DECK[1]
    for i in 0..MAX_SELECT_CANDS {
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            32 + i,
            actor_out,
            token_ids_out,
            V12_SELECT_CANDS_TOK_START + i,
        );
    }
    for i in 0..MAX_SUMMONS {
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            37 + i,
            actor_out,
            token_ids_out,
            V12_MY_SUMMONS_TOK_START + i,
        );
    }
    for i in 0..MAX_SUPPORTS {
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            41 + i,
            actor_out,
            token_ids_out,
            V12_OPP_SUPPORTS_TOK_START + i,
        );
    }
    for i in 0..MAX_OPP_ACTIVE_SKILLS {
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            45 + i,
            actor_out,
            token_ids_out,
            V12_OPP_ACTIVE_SKILLS_TOK_START + i,
        );
    }
    // Slot-4 Technique for opponent (no opp-dice leak; `usage` in row[21])
    let (opp_tech_sidx, opp_tech_usage) = read_active_technique_usage(reg, p_opp);
    let opp_alive = p_opp
        .active_slot()
        .is_some_and(|s| p_opp.characters[s].alive);
    write_v12_skill_token(
        reg,
        opp_tech_sidx,
        4,
        false,
        opp_alive,
        opp_tech_usage,
        is_v2_reg,
        actor_out,
        token_ids_out,
        V12_OPP_ACTIVE_SKILLS_TOK_START + 4,
    );

    for i in 0..MAX_ENCODED_STATUSES_PER_SIDE {
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            49 + i,
            actor_out,
            token_ids_out,
            V12_MY_COMBAT_STATUS_TOK_START + i,
        );
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            57 + i,
            actor_out,
            token_ids_out,
            V12_OPP_COMBAT_STATUS_TOK_START + i,
        );
    }
    for i in 0..V10_STANDBY_BURSTS_LEN {
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            V10_MY_STANDBY_BURSTS_TOK_START + i,
            actor_out,
            token_ids_out,
            V12_MY_STANDBY_BURSTS_TOK_START + i,
        );
        copy_v10_tok(
            &v10_actor,
            &v10_ids,
            V10_OPP_STANDBY_BURSTS_TOK_START + i,
            actor_out,
            token_ids_out,
            V12_OPP_STANDBY_BURSTS_TOK_START + i,
        );
    }
    copy_v10_tok(
        &v10_actor,
        &v10_ids,
        OPP_DECK_TOK_IDX,
        actor_out,
        token_ids_out,
        V12_OPP_DECK_TOK_IDX,
    );

    // 4. Support plumbing: Kusava (`VAR_CARDPLAYED` -> row[11]) + own-only Vanarana (`VAR_D1/D2` -> row[14..16]).
    for (i, sp) in p_me
        .supports
        .as_slice()
        .iter()
        .take(MAX_SUPPORTS)
        .enumerate()
    {
        let ed = &reg.entities[sp.def_idx as usize];
        let base = V12_GLOBAL_FEAT_DIM + (21 + i) * V12_TOKEN_FEAT_DIM;
        if let Some(cp) = find_var_value(ed, &sp.vars, VAR_CARDPLAYED) {
            actor_out[base + 11] = norm_var(cp);
        }
        if let Some(d1) = find_var_value(ed, &sp.vars, VAR_D1) {
            actor_out[base + 14] = (d1 as f32) * 0.125;
        }
        if let Some(d2) = find_var_value(ed, &sp.vars, VAR_D2) {
            actor_out[base + 15] = (d2 as f32) * 0.125;
        }
    }
    for (i, sp) in p_opp
        .supports
        .as_slice()
        .iter()
        .take(MAX_SUPPORTS)
        .enumerate()
    {
        let ed = &reg.entities[sp.def_idx as usize];
        let base = V12_GLOBAL_FEAT_DIM + (V12_OPP_SUPPORTS_TOK_START + i) * V12_TOKEN_FEAT_DIM;
        if let Some(cp) = find_var_value(ed, &sp.vars, VAR_CARDPLAYED) {
            actor_out[base + 11] = norm_var(cp);
        }
        // Strictly hidden for opponent (zero leak of Vanarana stored dice d1/d2!).
        actor_out[base + 14] = 0.0;
        actor_out[base + 15] = 0.0;
    }

    // 5. Combat status plumbing: Shenhe `111072` `VAR_NOUSAGEEFFECT` -> row[16].
    for (i, cs) in p_me
        .combat_statuses
        .as_slice()
        .iter()
        .take(MAX_ENCODED_STATUSES_PER_SIDE)
        .enumerate()
    {
        let ed = &reg.entities[cs.def_idx as usize];
        if let Some(nu) = find_var_value(ed, &cs.vars, VAR_NOUSAGEEFFECT) {
            let base =
                V12_GLOBAL_FEAT_DIM + (V12_MY_COMBAT_STATUS_TOK_START + i) * V12_TOKEN_FEAT_DIM;
            actor_out[base + 16] = f32::from(u8::from(nu > 0));
        }
    }
    for (i, cs) in p_opp
        .combat_statuses
        .as_slice()
        .iter()
        .take(MAX_ENCODED_STATUSES_PER_SIDE)
        .enumerate()
    {
        let ed = &reg.entities[cs.def_idx as usize];
        if let Some(nu) = find_var_value(ed, &cs.vars, VAR_NOUSAGEEFFECT) {
            let base =
                V12_GLOBAL_FEAT_DIM + (V12_OPP_COMBAT_STATUS_TOK_START + i) * V12_TOKEN_FEAT_DIM;
            actor_out[base + 16] = f32::from(u8::from(nu > 0));
        }
    }

    // 6. Widened zones: MY/OPP_CHAR_STATUS[8], OPP_KNOWN_HAND[10], HISTORY[24].
    encode_char_statuses_v12(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        0,
        V12_MY_CHAR_STATUS_TOK_START,
    );
    encode_char_statuses_v12(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        3,
        V12_OPP_CHAR_STATUS_TOK_START,
    );
    encode_opp_known_hand_v12(
        reg,
        p_opp,
        state.round,
        &state.opp_pub.hand_entered_round[opp],
        is_v2_reg,
        actor_out,
        token_ids_out,
        V12_OPP_KNOWN_HAND_TOK_START,
    );
    encode_history_v12(
        history,
        me as u8,
        state.round,
        actor_out,
        token_ids_out,
        V12_HISTORY_TOK_START,
    );

    // 7. RESERVED[7] strictly zero-masked (`ctx_present = 0.0`).
    for i in 0..V12_RESERVED_TOK_LEN {
        let tok = V12_RESERVED_TOK_START + i;
        token_ids_out[tok] = 0;
        let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
        actor_out[base..base + V12_TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }

    let _ = TriggerOn::Initiative;
}

/// Convenience wrapper matching `encoder::encode_actor_f32_mask_with_bits` for `v12`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn encode_actor_v12_f32_mask_with_bits(
    game: &GameV2,
    reg: &RegistryV2,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = game.legal_action_bits(reg);
    encode_actor_features_v12(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    expand_bits_to_f32(bits, mask_out);
    bits
}

/// Encode `v12` observation + 96-dim privileged opponent state using a precomputed `legal_action_bits`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn encode_observation_f32_mask_with_bits_v12(
    reg: &RegistryV2,
    game: &GameV2,
    bits: u128,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; V12_PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features_v12(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    crate::encoder_v10::encode_critic_priv_v10(reg, &game.state, critic_priv_out);
    bits
}

/// Encode `v12` observation + 96-dim privileged opponent state and compute `legal_action_bits`.
#[inline]
pub fn encode_observation_f32_mask_v12(
    reg: &RegistryV2,
    game: &GameV2,
    actor_out: &mut [f32; V12_ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; V12_NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; V12_PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = game.legal_action_bits(reg);
    encode_observation_f32_mask_with_bits_v12(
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
    use crate::v2::state::{
        CombatStatusInst, DicePoolV2, GameConfigV2, RemovedInst, RngV2, SupportInst,
    };
    use crate::v2::types::{DiceKind, EntryStatusKind, PhaseKind, Uid};

    fn make_base_game() -> GameV2 {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut g = GameV2::new_game(
            reg,
            [1101, 1103, 1612],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::Cryo, 4);
        g.state.players[1].dice = DicePoolV2::EMPTY;
        g.state.players[1].dice.add(DiceKind::Pyro, 2);
        g.state.players[1].dice.add(DiceKind::Hydro, 3);
        g
    }

    #[test]
    fn v12_dimensions_lut_budget_and_reserved_zero_mask() {
        assert_eq!(V12_ACTOR_OBS_DIM, 3220);
        assert_eq!(V12_GLOBAL_FEAT_DIM, 148);
        assert_eq!(V12_NUM_ENTITY_TOKENS, 128);
        const { assert!(V12_TOTAL_LUT_BYTES <= 21 * 1024) };

        let reg = &REGISTRY_V2;
        let g = make_base_game();
        let mut a = [1.0f32; V12_ACTOR_OBS_DIM];
        let mut t = [7i32; V12_NUM_ENTITY_TOKENS];
        let mut e = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features_v12(
            reg,
            &g.state,
            g.history.as_slice(),
            0,
            &mut a,
            &mut t,
            &mut e,
        );
        for (tok, &tid) in t
            .iter()
            .enumerate()
            .take(V12_NUM_ENTITY_TOKENS)
            .skip(V12_RESERVED_TOK_START)
        {
            assert_eq!(tid, 0);
            let base = V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM;
            assert!(a[base..base + V12_TOKEN_FEAT_DIM].iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn v12_strict_zero_ulp_hidden_info_fuzz() {
        let reg = &REGISTRY_V2;
        let strategize = reg.find_entity(332004).unwrap();
        let paimon = reg.find_entity(322001).unwrap();
        let sweet_madame = reg.find_entity(333005).unwrap();
        let vanarana = reg.find_entity(321011).unwrap();
        let kusava = reg.find_entity(323008).unwrap();
        let shenhe_cs = reg.find_entity(111072).unwrap();
        let legend_def = reg
            .entities
            .iter()
            .position(|e| (e.tags & tag_bit::LEGEND) != 0)
            .unwrap() as u16;
        let citlali_opt = reg
            .entities
            .iter()
            .position(|e| {
                e.var_configs
                    .iter()
                    .any(|vc| vc.var_id == crate::v2::generated::meta::VAR_DURATION)
            })
            .map(|i| i as u16);

        let mut base = make_base_game();
        base.state.players[0].supports.push(SupportInst {
            uid: Uid(800),
            def_idx: vanarana,
            entry_status: EntryStatusKind::Settled,
            vars: [1, 2, 3, 0],
        });
        base.state.players[0].supports.push(SupportInst {
            uid: Uid(802),
            def_idx: kusava,
            entry_status: EntryStatusKind::Settled,
            vars: [2, 1, 0, 0],
        });
        base.state.players[1].supports.push(SupportInst {
            uid: Uid(801),
            def_idx: vanarana,
            entry_status: EntryStatusKind::Settled,
            vars: [1, 1, 2, 0],
        });
        base.state.players[0]
            .combat_statuses
            .push(CombatStatusInst {
                uid: Uid(810),
                def_idx: shenhe_cs,
                entry_status: EntryStatusKind::Settled,
                vars: [1, 2, 0, 0, 0, 0],
            });
        if let Some(cdef) = citlali_opt {
            base.state.players[1]
                .combat_statuses
                .push(CombatStatusInst {
                    uid: Uid(811),
                    def_idx: cdef,
                    entry_status: EntryStatusKind::Settled,
                    vars: [1, 2, 0, 0, 0, 0],
                });
        }
        let base_hist = [HistoryEntry {
            kind: history_kind::ELEMENTAL_TUNING,
            actor: 1,
            def_idx: strategize,
            param: 1,
            dice_spent: 1,
            round: 2,
            meta: 4,
        }];

        let encode = |st: &GameStateV2, hist: &[HistoryEntry]| {
            let mut a = [0.0f32; V12_ACTOR_OBS_DIM];
            let mut t = [0i32; V12_NUM_ENTITY_TOKENS];
            let mut e = [0i32; CHAR_EQUIP_SLOTS];
            let mut opp_bag = [0i32; V12_OPP_PLAYED_BAG_SLOTS];
            encode_actor_features_v12(reg, st, hist, 0, &mut a, &mut t, &mut e);
            encode_opp_played_bag_ids_from_state(st, hist, &mut opp_bag);
            (a, t, e, opp_bag)
        };

        let (a0, t0, e0, b0) = encode(&base.state, &base_hist);

        // Verify own-only plumbing IS encoded properly
        let my_vana_base = V12_GLOBAL_FEAT_DIM + 21 * V12_TOKEN_FEAT_DIM;
        assert_eq!(a0[my_vana_base + 14], 2.0 * 0.125);
        assert_eq!(a0[my_vana_base + 15], 3.0 * 0.125);
        let my_kusava_base = V12_GLOBAL_FEAT_DIM + 22 * V12_TOKEN_FEAT_DIM;
        assert_eq!(a0[my_kusava_base + 11], norm_var(2));
        let my_shenhe_base =
            V12_GLOBAL_FEAT_DIM + V12_MY_COMBAT_STATUS_TOK_START * V12_TOKEN_FEAT_DIM;
        assert_eq!(a0[my_shenhe_base + 16], 1.0);
        // Verify opp Vanarana d1/d2 are hidden (0.0)
        let opp_vana_base = V12_GLOBAL_FEAT_DIM + V12_OPP_SUPPORTS_TOK_START * V12_TOKEN_FEAT_DIM;
        assert_eq!(a0[opp_vana_base + 14], 0.0);
        assert_eq!(a0[opp_vana_base + 15], 0.0);

        let mut mut_st = base.state;
        // 1. non_initial_played[opp]
        mut_st.extensions.non_initial_played[1].push(888);
        // 2. opp Vanarana d1/d2
        mut_st.players[1].supports.as_mut_slice()[0].vars[1] = 6;
        mut_st.players[1].supports.as_mut_slice()[0].vars[2] = 7;
        // 3. Citlali / non-visible duration var on non-char
        if citlali_opt.is_some()
            && let Some(cs) = mut_st.players[1].combat_statuses.as_mut_slice().first_mut()
        {
            cs.vars[1] = 9;
        }
        // 4. unrevealed opp hand def_idx, vars, not_initial
        if let Some(hc) = mut_st.players[1].hands.as_mut_slice().first_mut() {
            hc.is_revealed = false;
            hc.def_idx = legend_def;
            hc.not_initial = !hc.not_initial;
            hc.vars = [7, 8, 9, 0];
        }
        // 5. opp pile + initial_pile_defs
        if let Some(pc) = mut_st.players[1].pile.as_mut_slice().first_mut() {
            pc.def_idx = paimon;
            pc.not_initial = !pc.not_initial;
            pc.vars = [3, 4, 5, 0];
        }
        mut_st.players[1].initial_pile_defs.clear();
        mut_st.players[1].initial_pile_defs.push(sweet_madame);
        // 6. opp dice lanes (fixed total = 5)
        mut_st.players[1].dice = DicePoolV2::EMPTY;
        mut_st.players[1].dice.add(DiceKind::Dendro, 5);
        // 7. removed_entities (both players)
        mut_st.players[0].removed_entities.push(RemovedInst {
            uid: Uid(901),
            def_idx: legend_def,
            ..RemovedInst::default()
        });
        mut_st.players[1].removed_entities.push(RemovedInst {
            uid: Uid(902),
            def_idx: sweet_madame,
            ..RemovedInst::default()
        });
        // 8. can_charged / rng / next_uid / step_count
        mut_st.players[1].can_charged = !mut_st.players[1].can_charged;
        mut_st.rng = RngV2::new_exact(999_999);
        mut_st.next_uid = 42_000;
        mut_st.step_count = 77;
        // 9. History opp ElementalTuning def_idx
        let mut_hist = [HistoryEntry {
            kind: history_kind::ELEMENTAL_TUNING,
            actor: 1,
            def_idx: legend_def,
            param: 1,
            dice_spent: 1,
            round: 2,
            meta: 4,
        }];

        let (a1, t1, e1, b1) = encode(&mut_st, &mut_hist);
        assert_eq!(a0, a1, "v12 actor_obs leaked hidden field");
        assert_eq!(t0, t1, "v12 token_ids leaked hidden field");
        assert_eq!(e0, e1, "v12 char_equip_ids leaked hidden field");
        assert_eq!(b0, b1, "v12 opp_played_bag leaked hidden field");

        // 10. SelectCard.kind invariance
        let mut sel0 = base.state;
        sel0.waiting = WaitingV2::SelectCard {
            who: 0,
            kind: 0,
            candidates: [strategize, paimon, INVALID_DEF, INVALID_DEF, INVALID_DEF],
            count: 2,
        };
        let mut sel1 = sel0;
        sel1.waiting = WaitingV2::SelectCard {
            who: 0,
            kind: 3,
            candidates: [strategize, paimon, INVALID_DEF, INVALID_DEF, INVALID_DEF],
            count: 2,
        };
        assert_eq!(encode(&sel0, &[]), encode(&sel1, &[]));

        // 11. RerollDice.remaining invariance in Roll phase
        let mut rr0 = base.state;
        rr0.phase = PhaseKind::Roll;
        rr0.waiting = WaitingV2::RerollDice {
            who: 0,
            remaining: 1,
        };
        let mut rr1 = rr0;
        rr1.waiting = WaitingV2::RerollDice {
            who: 0,
            remaining: 3,
        };
        assert_eq!(encode(&rr0, &[]), encode(&rr1, &[]));
    }

    #[test]
    fn v12_wire_exact_my_pile_bag_does_not_subtract_generated_cards() {
        let mut out = [0i32; V12_MY_PILE_BAG_SLOTS];
        // initial = [10, 10, 20], seen = [10, 99] (99 is generated!), live_gen = [99]
        encode_my_pile_bag_ids_wire_exact(&[10, 10, 20], &[10, 99], &[99], &mut out);
        assert_eq!(
            &out[..3],
            &[
                ENTITY_ID_BASE + 10,
                ENTITY_ID_BASE + 20,
                ENTITY_ID_BASE + 99,
            ]
        );
        assert!(out[3..].iter().all(|&x| x == 0));

        // GameV2 helper is permutation-invariant on own pile
        let g0 = make_base_game();
        let mut g1 = g0;
        if g1.state.players[0].pile.len() >= 2 {
            g1.state.players[0].pile.as_mut_slice().swap(0, 1);
        }
        let mut b0 = [0i32; V12_MY_PILE_BAG_SLOTS];
        let mut b1 = [0i32; V12_MY_PILE_BAG_SLOTS];
        encode_my_pile_bag_ids(&g0, &mut b0);
        encode_my_pile_bag_ids(&g1, &mut b1);
        assert_eq!(b0, b1);
    }

    #[test]
    fn v12_globals_144_148_technique_usage_and_illuga_ex0() {
        let reg = &REGISTRY_V2;
        let adv_def = reg
            .entities
            .iter()
            .position(|e| (e.tags & tag_bit::ADVENTURE_SPOT) != 0)
            .expect("adventureSpot entity exists") as u16;
        let tech_def = reg
            .entities
            .iter()
            .position(|e| {
                e.technique_skill != INVALID_SKILL
                    && e.var_configs.iter().any(|vc| vc.var_id == VAR_USAGE)
            })
            .expect("technique equipment with usage exists") as u16;

        let mut g = make_base_game();
        g.state.players[1].pile.clear();
        for i in 0..4 {
            g.state.players[0].supports.push(SupportInst {
                uid: Uid(600 + i),
                def_idx: adv_def,
                entry_status: EntryStatusKind::Settled,
                vars: [0; 4],
            });
        }
        g.state.waiting = WaitingV2::SelectCard {
            who: 0,
            kind: 0,
            candidates: [INVALID_DEF; 5],
            count: 0,
        };
        // Illuga 1612 is in MY_CHARS[2]: populate extra_vars[0]
        g.state.players[0].characters[2].extra_vars = [1, 0, 0, 0];
        // Attach Technique equipment to BOTH active characters with distinct usage values
        let usage_slot = reg.entities[tech_def as usize]
            .var_configs
            .iter()
            .position(|vc| vc.var_id == VAR_USAGE)
            .unwrap();
        let mut my_vars = [0i32; 3];
        my_vars[usage_slot] = 3;
        let mut opp_vars = [0i32; 3];
        opp_vars[usage_slot] = 2;
        g.state.players[0].characters[0]
            .entities
            .push(crate::v2::state::CharEntityInst {
                uid: Uid(650),
                def_idx: tech_def,
                entry_status: EntryStatusKind::Settled,
                vars: my_vars,
            });
        g.state.players[1].characters[0]
            .entities
            .push(crate::v2::state::CharEntityInst {
                uid: Uid(651),
                def_idx: tech_def,
                entry_status: EntryStatusKind::Settled,
                vars: opp_vars,
            });

        let mut a = [0.0f32; V12_ACTOR_OBS_DIM];
        let mut t = [0i32; V12_NUM_ENTITY_TOKENS];
        let mut e = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features_v12(
            reg,
            &g.state,
            g.history.as_slice(),
            0,
            &mut a,
            &mut t,
            &mut e,
        );
        assert_eq!(a[144], 1.0, "opp_pile_empty");
        assert_eq!(a[145], 1.0, "has_adventure_spot");
        assert_eq!(a[146], 1.0, "select_will_fizzle heuristic");
        assert_eq!(a[147], 0.0, "mull_hand_len only active in SwitchHands");
        assert_eq!(
            a[V12_GLOBAL_FEAT_DIM + 2 * V12_TOKEN_FEAT_DIM + 20],
            norm_var(1),
            "Illuga 1612 ex0"
        );
        assert_eq!(
            a[V12_GLOBAL_FEAT_DIM + 20 * V12_TOKEN_FEAT_DIM + 21],
            norm_var(3),
            "my Technique slot-4 usage"
        );
        assert_eq!(
            a[V12_GLOBAL_FEAT_DIM
                + (V12_OPP_ACTIVE_SKILLS_TOK_START + 4) * V12_TOKEN_FEAT_DIM
                + 21],
            norm_var(2),
            "opp Technique slot-4 usage"
        );
        assert_eq!(
            a[V12_GLOBAL_FEAT_DIM + (V12_OPP_ACTIVE_SKILLS_TOK_START + 4) * V12_TOKEN_FEAT_DIM + 9],
            0.0,
            "opp Technique SKF_GAIN_ENERGY suppressed"
        );

        // SwitchHands exposes mull_hand_len / 10.0
        g.state.waiting = WaitingV2::SwitchHands { who: 0 };
        let expected_mull = (g.state.players[0].hands.len().min(10) as f32) * INV_10;
        encode_actor_features_v12(
            reg,
            &g.state,
            g.history.as_slice(),
            0,
            &mut a,
            &mut t,
            &mut e,
        );
        assert!((a[147] - expected_mull).abs() < 1e-6);
    }

    #[test]
    fn v12_history_reads_up_to_24_entries_and_opp_known_hand_widens_to_10() {
        let reg = &REGISTRY_V2;
        let strategize = reg.find_entity(332004).unwrap();
        let mut g = make_base_game();
        // Reveal up to 10 opponent hand cards (fill to 10)
        while g.state.players[1].hands.len() < 10 {
            let mut hc = g.state.players[1].hands.as_slice()[0];
            hc.uid = Uid(700 + g.state.players[1].hands.len() as u16);
            hc.is_revealed = true;
            g.state.players[1].hands.push(hc);
        }
        for hc in g.state.players[1].hands.as_mut_slice() {
            hc.is_revealed = true;
        }
        let hist: Vec<HistoryEntry> = (0..24)
            .map(|i| HistoryEntry {
                kind: history_kind::PLAY_CARD,
                actor: (i & 1) as u8,
                def_idx: strategize,
                param: 0,
                dice_spent: 1,
                round: 1,
                meta: i as u8,
            })
            .collect();
        let mut a = [0.0f32; V12_ACTOR_OBS_DIM];
        let mut t = [0i32; V12_NUM_ENTITY_TOKENS];
        let mut e = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features_v12(reg, &g.state, &hist, 0, &mut a, &mut t, &mut e);
        for i in 0..10 {
            assert_ne!(t[V12_OPP_KNOWN_HAND_TOK_START + i], 0);
        }
        for i in 0..24 {
            assert_ne!(t[V12_HISTORY_TOK_START + i], 0);
            let base = V12_GLOBAL_FEAT_DIM + (V12_HISTORY_TOK_START + i) * V12_TOKEN_FEAT_DIM;
            assert!((a[base + 5] - (i as f32) * INV_24).abs() < 1e-6);
        }
    }
}
