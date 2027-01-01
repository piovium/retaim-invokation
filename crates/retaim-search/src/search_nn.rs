// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v5.2 Gumbel Sequential Halving (`g = 0` at test time) + Coherent-Particle SO-ISMCTS:
// - Iterative-deepening lethal DFS (`depth 1..=9`, Dynamic POR + CDCL proof-depth TT, 1024 nodes, <=10 ms, ∀ ChooseActive, DeclareEnd summon kills)
// - Shared observer prefix + `particle_id`-partitioned opponent nodes over a flat `Vec<SoChild>` arena
// - Persistent `K = num_worlds.clamp(1, 32)` coherent particles sampled from `OppDeckPosterior` (whole-deck Bayesian template posterior)
// - Multi-bucket opponent tuning collapse (`OPP_TUNE_BUCKET_DEF = 0xFFE`, keeping Empowerment `206` Omni yield & Narwhal `122041` cost buckets split) keeping observer tuning uncollapsed
// - Duplicate unattached hand-card prior summing + lowest legal `action_idx` stepping per world
// - Root evaluated ONCE via `forward_search_with_belief` -> `(prior, V_pub, belief[64])`
// - Zero-covariate-shift leaf evaluation via decoupled `V_pub(ctx)` (`forward_search`) + FNV-1a cache
// - Rules-legal universal Bayesian determinization from `REGISTRY_V2` + `decks/universal.toml` (zero hidden-info peeking!)
// - Zero-virtual-loss root waves via Gumbel Sequential Halving (`g = 0` deterministic test-time ranking)
// - Hard `Instant` deadline bounding compatible with live `SSERpc.timer` + finer GPU buckets `[8, 16, 24, 32, 48, 64]`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use half::f16;
use rayon::prelude::*;
use retaim_core::action::{
    ACTION_SPACE_SIZE, Action, IDX_DECLARE_END, IDX_MULLIGAN_BASE, IDX_PLAY_BASE, IDX_REROLL_BASE,
    IDX_SELECT_BASE, IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE,
    NUM_REROLL_PRESETS, PLAY_TARGETS_PER_CARD,
};
use retaim_core::deck_pool::{
    card_max_copies, card_required_char_tag, card_required_element, is_obtainable_action_card,
    talent_required_char_id,
};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, MY_DECK_SLOTS, NUM_ENTITY_TOKENS, NUM_THREAT_BUCKETS,
    PRIVILEGED_DIM, encode_actor_f32_mask_with_bits, encode_critic_priv, encode_my_deck_ids,
    threat_bucket_for_def,
};
use retaim_core::encoder_v10::{
    V10_PRIVILEGED_DIM, encode_actor_f32_mask_with_bits_v10, encode_critic_priv_v10,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::defs::{EntityDefV2, RegistryV2, SkillDefV2};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::generated::meta::{
    VAR_ATK, VAR_CARD0COST, VAR_COUNT, VAR_DAMAGEVALUE, VAR_DRAWNCARD, VAR_EFFECT,
    VAR_EXTRAMAXHEALTH, VAR_FEROCITY, VAR_HEALEDPTS, VAR_HINTICON, VAR_PLAYEDCARD, VAR_SHIELD,
    VAR_SUMMONS, VAR_SUPPORTS, VAR_USAGEPERROUND, VAR_USAGEPERROUND1, VAR_USAGEPERROUND2,
};
use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::resolver::PendingRequestCtx;
use retaim_core::v2::rl::{history_kind, reroll_keep_mask_to_pool, reroll_preset_to_keep_mask_v2};
use retaim_core::v2::state::{
    CardInst, DicePoolV2, GameStateV2, MAX_HANDS, MAX_INITIAL_PILE, MAX_PILE, PlayerStateV2, RngV2,
    WaitingV2,
};
use retaim_core::v2::types::{
    DefIdx, DetailedEvent, DiceKind, INVALID_DEF, INVALID_SKILL, MODIFY_ACTION_BITS, OppLegendHint,
    PhaseKind, TriggerOn, Uid, tag_bit,
};

use crate::evaluator::{LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator};

const FPU_REDUCTION: f32 = 0.25;
const DEFAULT_MAX_CONSIDERED_ACTIONS: usize = 8;
// 4-file batch sync: `MAX_WAVE_LEAVES` (here), `evaluator.rs` (buckets 96/128),
// `crates/retaim-ai/src/inference.rs` (`WARMUP_BUCKETS`, `MAX_COALESCE_BATCH`), and
// `crates/retaim-infer-metal/src/model_v6.rs` (`MAX_METAL_BATCH`).
const MAX_WAVE_LEAVES: usize = 128;
/// Maximum entries kept in a match-scoped stateless `MatchEvalCache`
/// (`<= 7/8 * 65_536` hashbrown buckets = `165.6 MiB` / `173.7 MB` across 10 rooms, avoiding the `131_072` cliff).
pub const MATCH_EVAL_CACHE_CAP: usize = 57_344;

struct EvalCacheEntry {
    lp16: [f16; ACTION_SPACE_SIZE],
    v: f32,
    last_seen: AtomicU32,
}

impl Clone for EvalCacheEntry {
    fn clone(&self) -> Self {
        Self {
            lp16: self.lp16,
            v: self.v,
            last_seen: AtomicU32::new(self.last_seen.load(Ordering::Relaxed)),
        }
    }
}

impl std::fmt::Debug for EvalCacheEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvalCacheEntry")
            .field("v", &self.v)
            .field("last_seen", &self.last_seen.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// Match-scoped bounded evaluation cache storing strictly stateless `(obs+mask+r0) -> (log_probs_f16, v_pub)`.
/// Uses non-cliff recency-based 25% eviction while preserving `&self` on [`Self::get`].
/// NEVER stores `particles` or `SoTree` state; safe to reuse across RPCs under immutable weights.
#[derive(Clone, Debug, Default)]
pub struct MatchEvalCache {
    map: HashMap<u64, EvalCacheEntry>,
    clock: u32,
}

impl MatchEvalCache {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            map: HashMap::with_capacity(cap.min(MATCH_EVAL_CACHE_CAP)),
            clock: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.map.clear();
        self.clock = 0;
    }

    #[inline]
    pub fn get(&self, key: &u64) -> Option<([f32; ACTION_SPACE_SIZE], f32)> {
        let entry = self.map.get(key)?;
        if entry.last_seen.load(Ordering::Relaxed) != self.clock {
            entry.last_seen.store(self.clock, Ordering::Relaxed);
        }
        let mut lp = [0.0f32; ACTION_SPACE_SIZE];
        for (dst, &src) in lp.iter_mut().zip(entry.lp16.iter()) {
            *dst = src.to_f32();
        }
        Some((lp, entry.v))
    }

    #[inline]
    pub fn insert(&mut self, key: u64, val: ([f32; ACTION_SPACE_SIZE], f32)) {
        self.clock = self.clock.wrapping_add(1);
        if self.map.len() >= MATCH_EVAL_CACHE_CAP && !self.map.contains_key(&key) {
            let target_keep = (MATCH_EVAL_CACHE_CAP * 3) / 4;
            let now = self.clock;
            let mut ages: Vec<u32> = self
                .map
                .values()
                .map(|e| now.wrapping_sub(e.last_seen.load(Ordering::Relaxed)))
                .collect();
            if ages.len() > target_keep {
                let (_, cutoff, _) = ages.select_nth_unstable(target_keep);
                let cutoff_age = *cutoff;
                let strictly_younger = ages.iter().filter(|&&a| a < cutoff_age).count();
                let mut tie_budget = target_keep.saturating_sub(strictly_younger);
                self.map.retain(|_, e| {
                    let age = now.wrapping_sub(e.last_seen.load(Ordering::Relaxed));
                    if age < cutoff_age {
                        true
                    } else if age == cutoff_age && tie_budget > 0 {
                        tie_budget -= 1;
                        true
                    } else {
                        false
                    }
                });
            }
        }
        let mut lp16 = [f16::ZERO; ACTION_SPACE_SIZE];
        for (dst, &src) in lp16.iter_mut().zip(val.0.iter()) {
            *dst = f16::from_f32(src);
        }
        self.map.insert(
            key,
            EvalCacheEntry {
                lp16,
                v: val.1,
                last_seen: AtomicU32::new(self.clock),
            },
        );
    }
}

#[derive(Clone, Debug)]
struct CarriedParticle {
    opp_hands: Vec<(DefIdx, bool, bool)>,
    opp_pile: Vec<(DefIdx, bool)>,
    opp_initial_pile_defs: Vec<DefIdx>,
    opp_dice: DicePoolV2,
}

#[derive(Clone, Copy, Debug, Default)]
struct CarryoverOppStats {
    opp_seen_n: u16,
    opp_hidden_rem: u16,
    opp_unseen_budget: u16,
    opp_n_tmpls: u16,
    opp_fallback_used: bool,
    opp_pair_fallback_used: bool,
    opp_post_cands: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CarryoverFingerprint {
    observer: u8,
    round: u16,
    current_turn: u8,
    first_end_player: u8,
    opp_hand_len: u8,
    opp_pile_len: u8,
    opp_dice_total: u8,
    opp_declared_end: bool,
    opp_legend_used: bool,
    opp_round_skills: u8,
    opp_techniques_played: u16,
    opp_card_played_len: u16,
    opp_active_uid: Uid,
    opp_active_hp: i16,
    opp_chars: [(i16, i16, bool, u8, u8); 3],
    opp_board_hash: u64,
    k_particles: u8,
    blind_opp_deck: bool,
    evidence_hash: u64,
}

/// Particle-only cross-RPC carryover for zero-opp-change / zero-own-draw fast-action chains.
/// NEVER reuses stale `GameV2` snapshots or `SoTree` nodes: on hit, transplants only hidden
/// opponent deck/hand/dice assignments onto the live `game` state and shuffles own pile.
#[derive(Clone, Debug, Default)]
pub struct SearchCarryover {
    fp: Option<CarryoverFingerprint>,
    opp_stats: CarryoverOppStats,
    particles: Vec<CarriedParticle>,
}

impl SearchCarryover {
    pub fn clear(&mut self) {
        self.fp = None;
        self.opp_stats = CarryoverOppStats::default();
        self.particles.clear();
    }
}

fn fnv1a_u64_mix(mut h: u64, x: u64) -> u64 {
    h ^= x;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

fn compute_carryover_fingerprint(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    k_particles: usize,
    blind_opp_deck: bool,
    evidence: Option<&OppDeckEvidence>,
) -> CarryoverFingerprint {
    let me = (observer & 1) as usize;
    let opp = me ^ 1;
    let p_opp = &game.state.players[opp];
    let opp_active_hp = p_opp
        .characters
        .iter()
        .find(|c| c.uid == p_opp.active_char_uid)
        .map_or(0, |c| c.hp as i16);
    let mut eh = 0xcbf2_9ce4_8422_2325_u64;
    if let Some(ev) = evidence {
        eh = fnv1a_u64_mix(eh, 1);
        for &(oid, cnt) in &ev.seen_initial_counts {
            eh = fnv1a_u64_mix(eh, (u64::from(oid) << 8) | u64::from(cnt));
        }
        eh = fnv1a_u64_mix(eh, u64::from(ev.hidden_initial_removed));
        for &(slot, ref ids, is_ni) in &ev.known_hand_slots {
            eh = fnv1a_u64_mix(eh, ((slot as u64) << 1) | u64::from(is_ni));
            for &id in ids {
                eh = fnv1a_u64_mix(eh, u64::from(id));
            }
        }
        for &m in &ev.min_known_dice {
            eh = fnv1a_u64_mix(eh, u64::from(m));
        }
        let lh_tag = match ev.legend_hint {
            OppLegendHint::Unconstrained => 0u64,
            OppLegendHint::Impossible => 1u64,
            OppLegendHint::OnlyHandSlot(s) => 2u64 | ((s as u64) << 8),
        };
        eh = fnv1a_u64_mix(eh, lh_tag);
    }
    for (slot, hc) in p_opp.hands.as_slice().iter().enumerate() {
        if hc.is_revealed {
            eh = fnv1a_u64_mix(
                eh,
                ((slot as u64) << 24)
                    | (u64::from(hc.def_idx) << 4)
                    | (u64::from(hc.not_initial) << 1)
                    | 1,
            );
        }
    }
    let opp_chars: [(i16, i16, bool, u8, u8); 3] = std::array::from_fn(|i| {
        let c = &p_opp.characters[i];
        (
            c.hp as i16,
            c.energy as i16,
            c.alive,
            c.aura as u8,
            c.entities.len().min(u8::MAX as usize) as u8,
        )
    });
    let mut bh = 0xcbf2_9ce4_8422_2325_u64;
    // Public opponent player flags and extension counters (matching `pub_infoset_hash`).
    bh = fnv1a_u64_mix(
        bh,
        u64::from(p_opp.can_charged)
            | (u64::from(p_opp.has_defeated) << 1)
            | (u64::from(p_opp.skip_next_turn) << 2)
            | ((p_opp.plunging as u64) << 3)
            | (u64::from(p_opp.defeated_switching) << 5),
    );
    for rs in p_opp.round_skill_log.as_slice() {
        bh = fnv1a_u64_mix(
            bh,
            u64::from(rs.char_def_idx) | (u64::from(rs.skill_idx) << 16),
        );
    }
    let ext = &game.state.extensions;
    bh = fnv1a_u64_mix(
        bh,
        u64::from(ext.lyresong_is_first[opp])
            | (u64::from(ext.frostflake_used[opp]) << 1)
            | (u64::from(ext.lunar_reaction_count[opp]) << 2)
            | (u64::from(ext.rite_of_resurrection_count[opp]) << 18),
    );
    bh = fnv1a_u64_mix(
        bh,
        u64::from(ext.radiance_in_flux_count[opp])
            | (u64::from(ext.disposed_support_count[opp]) << 16)
            | (u64::from(ext.disposed_support_and_summons[opp].0) << 32)
            | (u64::from(ext.disposed_support_and_summons[opp].1) << 48),
    );
    bh = fnv1a_u64_mix(bh, u64::from(ext.cold_water_play_card_count[opp]));
    bh = fnv1a_u64_mix(bh, ext.absorbed[opp].len() as u64);
    for &el in ext.absorbed[opp].as_slice() {
        bh = fnv1a_u64_mix(bh, u64::from(el));
    }
    bh = fnv1a_u64_mix(bh, ext.damage_types[opp].len() as u64);
    for &dt in ext.damage_types[opp].as_slice() {
        bh = fnv1a_u64_mix(bh, u64::from(dt));
    }
    for &d in ext.card_played[opp].as_slice() {
        bh = fnv1a_u64_mix(bh, u64::from(d));
    }
    for c in &p_opp.characters {
        bh = fnv1a_u64_mix(
            bh,
            u64::from(c.def_idx) | ((c.max_hp as u64) << 16) | ((c.max_energy as u64) << 32),
        );
        for &v in &c.extra_vars {
            bh = fnv1a_u64_mix(bh, v as u64);
        }
        bh = fnv1a_u64_mix(bh, SemanticMoveKey::hand_card_att_sig(p_opp, c.uid) as u64);
        for ent in c.entities.as_slice() {
            bh = fnv1a_u64_mix(bh, u64::from(ent.def_idx));
            let vis = visible_var_value(&reg.entities[usize::from(ent.def_idx)], &ent.vars);
            bh = fnv1a_u64_mix(bh, vis as u64);
            bh = fnv1a_u64_mix(
                bh,
                SemanticMoveKey::hand_card_att_sig(p_opp, ent.uid) as u64,
            );
        }
    }
    bh = fnv1a_u64_mix(bh, p_opp.supports.len() as u64);
    for sp in p_opp.supports.as_slice() {
        bh = fnv1a_u64_mix(bh, u64::from(sp.def_idx));
        let vis = visible_var_value(&reg.entities[usize::from(sp.def_idx)], &sp.vars);
        bh = fnv1a_u64_mix(bh, vis as u64);
        bh = fnv1a_u64_mix(bh, SemanticMoveKey::hand_card_att_sig(p_opp, sp.uid) as u64);
    }
    bh = fnv1a_u64_mix(bh, p_opp.summons.len() as u64);
    for sm in p_opp.summons.as_slice() {
        bh = fnv1a_u64_mix(bh, u64::from(sm.def_idx));
        let vis = visible_var_value(&reg.entities[usize::from(sm.def_idx)], &sm.vars);
        bh = fnv1a_u64_mix(bh, vis as u64);
        bh = fnv1a_u64_mix(bh, SemanticMoveKey::hand_card_att_sig(p_opp, sm.uid) as u64);
    }
    bh = fnv1a_u64_mix(bh, p_opp.combat_statuses.len() as u64);
    for cs in p_opp.combat_statuses.as_slice() {
        bh = fnv1a_u64_mix(bh, u64::from(cs.def_idx));
        let vis = visible_var_value(&reg.entities[usize::from(cs.def_idx)], &cs.vars);
        bh = fnv1a_u64_mix(bh, vis as u64);
        bh = fnv1a_u64_mix(bh, SemanticMoveKey::hand_card_att_sig(p_opp, cs.uid) as u64);
    }
    // Strictly public hand-hosted attachment metadata only; never mix unrevealed def_idx/not_initial.
    for (slot, hc) in p_opp.hands.as_slice().iter().enumerate() {
        let att_sig = SemanticMoveKey::hand_card_att_sig(p_opp, hc.uid);
        if att_sig != 0 {
            bh = fnv1a_u64_mix(bh, ((slot as u64) << 16) | u64::from(att_sig));
        }
    }
    for &b in &game.state.public_played_buckets[opp] {
        bh = fnv1a_u64_mix(bh, u64::from(b));
    }
    CarryoverFingerprint {
        observer: observer & 1,
        round: game.state.round,
        current_turn: game.state.current_turn,
        first_end_player: game.state.first_end_player,
        opp_hand_len: p_opp.hands.len().min(u8::MAX as usize) as u8,
        opp_pile_len: p_opp.pile.len().min(u8::MAX as usize) as u8,
        opp_dice_total: p_opp.dice.total(),
        opp_declared_end: p_opp.declared_end,
        opp_legend_used: p_opp.legend_used,
        opp_round_skills: p_opp.round_skill_log.len().min(u8::MAX as usize) as u8,
        opp_techniques_played: game.state.extensions.techniques_played_count[opp],
        opp_card_played_len: game.state.extensions.card_played[opp]
            .len()
            .min(u16::MAX as usize) as u16,
        opp_active_uid: p_opp.active_char_uid,
        opp_active_hp,
        opp_chars,
        opp_board_hash: bh,
        k_particles: k_particles.min(u8::MAX as usize) as u8,
        blind_opp_deck,
        evidence_hash: eh,
    }
}

fn try_transplant_carryover(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    fp: CarryoverFingerprint,
    carry: &SearchCarryover,
    rng: &mut MinStdRng,
) -> Option<Vec<GameV2>> {
    if carry.fp != Some(fp) || carry.particles.len() != usize::from(fp.k_particles) {
        return None;
    }
    let opp = ((observer & 1) ^ 1) as usize;
    let hand_len = game.state.players[opp].hands.len();
    let pile_len = game.state.players[opp].pile.len();
    let mut out = Vec::with_capacity(carry.particles.len());
    for cp in &carry.particles {
        if cp.opp_hands.len() != hand_len || cp.opp_pile.len() != pile_len {
            return None;
        }
        let mut det = *game;
        det.state.rng = RngV2::new_exact(rng.next_u32().max(1));
        let p_opp = &mut det.state.players[opp];
        p_opp.dice = cp.opp_dice;
        for (hc, &(didx, not_init, is_rev)) in p_opp
            .hands
            .as_mut_slice()
            .iter_mut()
            .zip(cp.opp_hands.iter())
        {
            hc.def_idx = didx;
            hc.not_initial = not_init;
            hc.is_revealed = is_rev;
            hc.uninit_vars = false;
            hc.vars = retaim_core::v2::primitives::compute_inserted_vars(
                reg.entities[usize::from(didx)].var_configs,
                None,
                &[],
                false,
            );
        }
        for (pc, &(didx, not_init)) in p_opp.pile.as_mut_slice().iter_mut().zip(cp.opp_pile.iter())
        {
            pc.def_idx = didx;
            pc.not_initial = not_init;
            pc.is_revealed = false;
            pc.uninit_vars = false;
            pc.vars = retaim_core::v2::primitives::compute_inserted_vars(
                reg.entities[usize::from(didx)].var_configs,
                None,
                &[],
                false,
            );
        }
        p_opp.initial_pile_defs.clear();
        for &didx in &cp.opp_initial_pile_defs {
            let _ = p_opp.initial_pile_defs.push(didx);
        }
        p_opp.listen_dirty = true;
        shuffle_own_pile(&mut det, observer, rng);
        out.push(det);
    }
    Some(out)
}

fn capture_carryover(
    particles: &[GameV2],
    observer: u8,
    fp: CarryoverFingerprint,
    opp_stats: CarryoverOppStats,
    carry: &mut SearchCarryover,
) {
    let opp = ((observer & 1) ^ 1) as usize;
    carry.fp = Some(fp);
    carry.opp_stats = opp_stats;
    carry.particles.clear();
    carry.particles.reserve(particles.len());
    for det in particles {
        let p_opp = &det.state.players[opp];
        carry.particles.push(CarriedParticle {
            opp_hands: p_opp
                .hands
                .as_slice()
                .iter()
                .map(|c| (c.def_idx, c.not_initial, c.is_revealed))
                .collect(),
            opp_pile: p_opp
                .pile
                .as_slice()
                .iter()
                .map(|c| (c.def_idx, c.not_initial))
                .collect(),
            opp_initial_pile_defs: p_opp.initial_pile_defs.as_slice().to_vec(),
            opp_dice: p_opp.dice,
        });
    }
}
const LETHAL_DFS_MAX_DEPTH: usize = 9;
const LETHAL_DFS_MAX_NODES: usize = 1024;
const LETHAL_DFS_TIME_CAP_MS: u64 = 10;
const DEFENSIVE_LETHAL_MAX_DEPTH: usize = 3;
const DEFENSIVE_LETHAL_MAX_NODES: usize = 160;
const DEFENSIVE_LETHAL_PER_CAND_US: u64 = 1_500;
const DEFENSIVE_LETHAL_TIME_CAP_MS: u64 = 12;
const DEFAULT_OOD_TAIL_THRESHOLD: f32 = -18.0;
const SHARED_PARTICLE: u8 = u8::MAX;
pub const MAX_PARTICLES: usize = 32;
const _: () = assert!(MAX_PARTICLES <= 64);
const MAX_SEMANTIC_EDGES: usize = 160;
const OPP_TUNE_BUCKET_DEF: u16 = 0xFFE;
const OPP_TUNE_COLLAPSED_KEY: SemanticMoveKey = SemanticMoveKey::pack(4, OPP_TUNE_BUCKET_DEF, 0, 0);

#[inline]
const fn is_opp_tune_bucket(key: SemanticMoveKey) -> bool {
    (key.0 & 0x7) == 4 && ((key.0 >> 3) & 0xFFF) == (OPP_TUNE_BUCKET_DEF as u64)
}

#[inline]
fn opp_tune_bucket_key(
    reg: &RegistryV2,
    state: &GameStateV2,
    action_idx: usize,
) -> SemanticMoveKey {
    let actor = state.current_actor().unwrap_or(0) & 1;
    let p = &state.players[actor as usize];
    let hand_idx = action_idx - IDX_TUNE_BASE;
    let Some(hc) = p.hands.as_slice().get(hand_idx) else {
        return OPP_TUNE_COLLAPSED_KEY;
    };
    let (eff_cost, tuning_target, _, _) =
        retaim_core::v2::primitives::effective_card_cost(reg, state, actor, hc.uid, hc.def_idx);
    // Low 4 bits: tuning target lane (0 = active element, 8 = Omni e.g. Empowerment 206).
    // Bits 4..8: when a live combat status declares compiled `VAR_CARD0COST`
    // (e.g. DeepDevourersDomain), split opponent tuning by effective cost bucket (1..=15).
    let tune_lane = (tuning_target as u16) & 0xF;
    let has_cost_bucket_status = p.combat_statuses.as_slice().iter().any(|cs| {
        reg.entities
            .get(usize::from(cs.def_idx))
            .is_some_and(|ed| ed.var_configs.iter().any(|vc| vc.var_id == VAR_CARD0COST))
    });
    let cost_bucket = if has_cost_bucket_status {
        (1u16 + u16::from(eff_cost.dice_total().min(14))) << 4
    } else {
        0
    };
    SemanticMoveKey::pack(4, OPP_TUNE_BUCKET_DEF, 0, tune_lane | cost_bucket)
}

// Guard 12-bit `SemanticMoveKey` def_idx / skill_idx (4094/4095 reserved for sentinels), 3-bit target_slot, and threat-bucket bounds at compile time.
const _: () = assert!(REGISTRY_V2.entities.len() < (OPP_TUNE_BUCKET_DEF as usize));
const _: () = assert!(REGISTRY_V2.skills.len() < 4095);
const _: () = assert!(REGISTRY_V2.characters.len() < 4095);
const _: () = assert!(PLAY_TARGETS_PER_CARD <= 8);
const _: () = assert!(32 + NUM_THREAT_BUCKETS == PRIVILEGED_DIM);

#[derive(Clone, Debug)]
pub struct BeliefSearchConfig {
    /// Target wave parallelism / determinization diversity factor (`total_sims = num_worlds * sims_per_world`).
    pub num_worlds: usize,
    /// Simulations per world budget factor.
    pub sims_per_world: usize,
    /// PUCT exploration constant for depth >= 1 SO-ISMCTS selection.
    pub c_puct: f32,
    /// Initial number of top-prior root candidates considered by Gumbel Sequential Halving.
    pub max_considered_actions: usize,
    /// Optional hard wall-clock budget in milliseconds (overridden if explicit `Instant` deadline is passed).
    pub deadline_ms: Option<u64>,
    /// When `true`, determinization never peeks at the opponent's hidden hand/pile/`initial_pile_defs`
    /// and instead samples a rules-legal Bayesian deck completion consistent with public evidence.
    pub blind_opp_deck: bool,
    /// When `true`, opponent leaves (`leaf.actor != root_actor`) evaluate `oracle_win_val`
    /// using `encode_critic_priv` (which encodes the observer's own exact hand/dice/pile — zero leak!).
    pub use_opp_oracle_leaf: bool,
    /// Opt-in symmetric oracle critic leaf value on BOTH observer and opponent leaves (`V_world` gate).
    pub use_sym_oracle_leaf: bool,
    /// Threshold on pre-halving `root_rel_lp` below which Action roots incur linear OOD tail penalty.
    pub ood_tail_threshold: f32,
    /// Minimum number of top-prior root candidates preserved by Action-root nucleus pruning.
    pub root_min_keep: usize,
    /// Opt-in posterior tilt favoring unseen burst-staple cards (`0.0` = disabled, clamped to `[0.0, 3.0]`).
    pub opp_burst_tilt: f32,
    /// Opt-in archetype-blind Dirichlet tech-swap prior floor on exact-team draws (`0.0` = disabled, clamped to `[0.0, 0.25]`).
    pub opp_tech_floor: f32,
    /// Opt-in dynamic early-stopping based on paired-CRN inter-world Q-diff variance.
    pub adaptive_budget: bool,
    /// Opt-in tempered Belief Head `[32..64]` hand-vs-pile ordering inside template sampling.
    pub belief_hand_order: bool,
    /// Opt-in `deck.weight` prior weighting inside `OppDeckPosterior` template scoring.
    pub weight_opp_templates: bool,
    /// Opt-in ESS-floored Soft/Ridge Meucci Entropy Pooling over live 32-bucket Belief Head.
    pub meucci_ep: bool,
    /// Opt-in multiplicative chi^2-regularized RPO-MCTS selection at interior `SoTree` nodes.
    pub rpo_mcts: bool,
    /// Opt-in finalist-only (`m=2`, `min_cnt>=8`) pooled-DOF cumulant-debiased SDE-ERM beta.
    pub dro_beta: f32,
    /// Opt-in MG-Round Cutoff: treat depth >= 1 round-crossing states (`round > root_round`)
    /// as round-boundary leaves immediately instead of expanding future-round dice trees.
    pub mg_round_cutoff: bool,
    /// Opt-in Rescued NA-ST-MPC Dual Progressive Hedging weight (`0.0` = disabled).
    /// Penalizes strategy-fused divergence across observer nodes sharing a public infoset.
    pub na_st_mpc_rho: f32,
    /// Opt-in Root Quantal `ε`-Pooling EV tolerance (`0.0` = disabled).
    /// Samples deterministically among visited finalists within `best_q - ε`.
    pub quantal_eps_pool: f32,
    /// Opt-in `U(1) x Z_2` Full-MPS deck prior blend weight in `[0.0, 1.0]` (`0.0` = disabled).
    pub mps_prior_weight: f32,
    /// Optional explicit path to an RMPS v1 binary; when `None` and `mps_prior_weight > 0.0`,
    /// auto-resolves `runs/mps_prior_chi8.bin`.
    pub mps_prior_path: Option<String>,
    /// Disable the defensive 3-ply opponent-lethal guard (for unbiased ExIt training targets).
    pub disable_def_guard: bool,
    /// Maximum depth for bounded lethal DFS (`0` disables; defaults to `LETHAL_DFS_MAX_DEPTH = 9`).
    pub max_lethal_depth: usize,
    /// M1 `P0-4`: preserve legal `DeclareEnd` / top-prior `SwitchActive` safety floor before pruning.
    pub structural_safety_floor: bool,
    /// M1 `P0-1b`: batched opponent-view `InitActives` particle marginalization (zero Seat-1 leak).
    pub init_actives_marginalize: bool,
    /// M1: particle-only cross-RPC carryover across fast-action chains.
    pub particle_carryover: bool,
    /// M1: Probe-Then-Commit VOI (`1/sqrt(active_rooms)` scaling + `voi_probe_commit` early exit).
    pub probe_voi: bool,
    /// M1: OT-residual adaptive EB weight `w_mps` (overrides static `mps_prior_weight > 0`).
    pub adaptive_mps_weight: bool,
    /// M1: `Blue-Noise Delta-Sigma` stratified MPS/template particle sampling (+ post-shuffle).
    pub blue_noise_particles: bool,
    /// M1: clamped `+beta ln q(x)` Forensic LR background-rate normalization on OT tech-swap branch.
    pub forensic_lr: bool,
    /// Opt-in Public-Obs Observer Merge DAG (`opp` remains strictly particle-partitioned).
    pub public_obs_merge: bool,
    /// Opt-in stratified Binomial RollPhase CRN across persistent search particles.
    pub stratified_roll_crn: bool,
}

impl BeliefSearchConfig {
    /// Disable all M1 search/belief upgrades (used only by arena `--legacy-search-{a,b}` A/B).
    pub fn disable_m1_features(&mut self) {
        self.structural_safety_floor = false;
        self.init_actives_marginalize = false;
        self.particle_carryover = false;
        self.probe_voi = false;
        self.adaptive_mps_weight = false;
        self.blue_noise_particles = false;
        self.forensic_lr = false;
    }
}

impl Default for BeliefSearchConfig {
    fn default() -> Self {
        Self {
            num_worlds: 8,
            sims_per_world: 16,
            c_puct: 1.5,
            max_considered_actions: DEFAULT_MAX_CONSIDERED_ACTIONS,
            deadline_ms: None,
            blind_opp_deck: true,
            use_opp_oracle_leaf: false,
            use_sym_oracle_leaf: false,
            ood_tail_threshold: DEFAULT_OOD_TAIL_THRESHOLD,
            root_min_keep: 2,
            opp_burst_tilt: 0.0,
            opp_tech_floor: 0.0,
            adaptive_budget: false,
            belief_hand_order: false,
            weight_opp_templates: false,
            meucci_ep: false,
            rpo_mcts: false,
            dro_beta: 0.0,
            mg_round_cutoff: false,
            na_st_mpc_rho: 0.0,
            quantal_eps_pool: 0.0,
            mps_prior_weight: 0.0,
            mps_prior_path: None,
            disable_def_guard: false,
            max_lethal_depth: LETHAL_DFS_MAX_DEPTH,
            structural_safety_floor: true,
            init_actives_marginalize: true,
            particle_carryover: true,
            probe_voi: true,
            adaptive_mps_weight: true,
            blue_noise_particles: true,
            forensic_lr: true,
            public_obs_merge: false,
            stratified_roll_crn: false,
        }
    }
}

/// Public opponent initial-deck evidence supplied by `ShadowSession`.
#[derive(Clone, Debug, Default)]
pub struct OppDeckEvidence {
    pub seen_initial_counts: Vec<(u32, u8)>,
    pub hidden_initial_removed: u8,
    /// Publicly revealed or AOT-inferred opponent hand slots:
    /// `(slot_idx, candidate_official_ids, is_non_initial)`.
    pub known_hand_slots: Vec<(usize, Vec<u32>, bool)>,
    /// Minimum known opponent dice counts per `DicePoolV2` lane (`0 = Omni, 1..=7 = Cryo..=Dendro`).
    pub min_known_dice: [u8; 8],
    /// Constraint on whether/where the opponent can hold an Arcane Legend card.
    pub legend_hint: OppLegendHint,
}

/// Zero-alloc semantic move identity invariant to shifting hand-card indices:
/// - bits `0..3`:   kind tag (0=Switch/Choose, 1=Skill, 2=Technique, 3=PlayCard, 4=Tune, 5=DeclareEnd, 6=Mulligan/Reroll, 7=Select)
/// - bits `3..15`:  12-bit `def_idx` / `skill_idx` / mulligan mask / reroll preset / select choice
/// - bits `15..18`: 3-bit `target_slot` (or sub-kind discriminator for Mulligan vs Reroll)
/// - bits `18..32`: 14-bit hand-card attachment signature (`0` when unattached; bit 13 set whenever attached)
/// - bits `32..36`: 4-bit `sub_target` (`0` unless multi-RL-target action)
/// - bits `36..40`: 4-bit `run_occ` (contiguous-run ordinal for hand-order-sensitive states)
/// - bit  `40`:     `not_initial`
/// - bit  `41`:     `is_revealed`
/// - bits `42..58`: 16-bit `vars_sig` (`0` when all `hc.vars` are 0; MSB `0x8000` set otherwise)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SemanticMoveKey(u64);

impl SemanticMoveKey {
    #[inline]
    const fn pack(kind: u8, def_idx: u16, target_slot: u8, att_sig: u16) -> Self {
        Self::pack_full(kind, def_idx, target_slot, att_sig, 0, 0, false, false, 0)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    const fn pack_full(
        kind: u8,
        def_idx: u16,
        target_slot: u8,
        att_sig: u16,
        sub_target: u8,
        run_occ: u8,
        not_initial: bool,
        is_revealed: bool,
        vars_sig: u16,
    ) -> Self {
        let k = (kind as u64) & 0x7;
        let d = (def_idx as u64) & 0xFFF;
        let t = (target_slot as u64) & 0x7;
        let a = (att_sig as u64) & 0x3FFF;
        let st = (sub_target as u64) & 0xF;
        let ro = (run_occ as u64) & 0xF;
        let ni = (not_initial as u64) & 0x1;
        let ir = (is_revealed as u64) & 0x1;
        let vs = vars_sig as u64;
        Self(
            k | (d << 3)
                | (t << 15)
                | (a << 18)
                | (st << 32)
                | (ro << 36)
                | (ni << 40)
                | (ir << 41)
                | (vs << 42),
        )
    }

    /// Mask off `sub_target` (bits 32..36) and `run_occ` (bits 36..40) to group split siblings.
    #[inline]
    const fn base_group_key(self) -> u64 {
        self.0 & !((0xFu64 << 32) | (0xFu64 << 36))
    }

    /// Mask off ONLY `run_occ` (bits 36..40), preserving `sub_target` (bits 32..36).
    /// Used by `sibling_tie_early_stop` so distinct `sub_target`s are never treated as ties.
    #[inline]
    const fn run_occ_group_key(self) -> u64 {
        self.0 & !(0xFu64 << 36)
    }

    #[inline]
    fn hand_card_vars_sig(vars: &[i32; 4]) -> u16 {
        if vars[0] == 0 && vars[1] == 0 && vars[2] == 0 && vars[3] == 0 {
            return 0;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &v in vars {
            h ^= v as u32 as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (((h ^ (h >> 16) ^ (h >> 32)) as u16) & 0x7FFF) | 0x8000
    }

    /// Exact contiguous-run ordinal for hand equivalence tuple
    /// `(def_idx, att_sig, not_initial, is_revealed, vars)`.
    /// Increments only when an identical card reappears after an intervening different card,
    /// keeping adjacent identical copies merged and unique cards shift-invariant.
    #[inline]
    fn hand_card_run_occ(p: &PlayerStateV2, hand_idx: usize) -> u8 {
        let hand = p.hands.as_slice();
        let Some(target) = hand.get(hand_idx) else {
            return 0;
        };
        let target_sig = (
            target.def_idx,
            Self::hand_card_att_sig(p, target.uid),
            target.not_initial,
            target.is_revealed,
            target.vars,
        );
        let mut occ = 0u8;
        let mut in_matching_run = false;
        for hc in &hand[..hand_idx] {
            let sig = (
                hc.def_idx,
                Self::hand_card_att_sig(p, hc.uid),
                hc.not_initial,
                hc.is_revealed,
                hc.vars,
            );
            if sig == target_sig {
                in_matching_run = true;
            } else if in_matching_run {
                occ = occ.saturating_add(1);
                in_matching_run = false;
            }
        }
        occ.min(15)
    }

    #[inline]
    fn hand_card_att_sig(p: &PlayerStateV2, card_uid: Uid) -> u16 {
        let mut has_any = false;
        let mut acc = 0u64;
        for att in p.attachments.as_slice() {
            if att.host_uid == card_uid {
                has_any = true;
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                h ^= u64::from(att.def_idx);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
                h ^= att.layer as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
                // Commutative combination so insertion order of identical attachments never splits keys.
                acc = acc.wrapping_add(h);
            }
        }
        if !has_any {
            0
        } else {
            (((acc ^ (acc >> 13) ^ (acc >> 26)) as u16) & 0x1FFF) | 0x2000
        }
    }

    #[inline]
    fn visible_skill_idx(reg: &RegistryV2, p: &PlayerStateV2, vis_slot: usize) -> u16 {
        let Some(aslot) = p.active_slot() else {
            return vis_slot as u16;
        };
        let cidx = usize::from(p.characters[aslot].def_idx);
        let Some(cdef) = reg.characters.get(cidx) else {
            return vis_slot as u16;
        };
        let mut seen = 0usize;
        for &sidx in cdef.declared_skills {
            let sdef = &reg.skills[sidx as usize];
            if sdef.trigger_on == TriggerOn::Initiative
                && sdef.init_cfg.is_some_and(|ic| !ic.hidden)
            {
                if seen == vis_slot {
                    return sidx;
                }
                seen += 1;
            }
        }
        vis_slot as u16
    }

    #[cfg(test)]
    #[inline]
    fn from_state_action(reg: &RegistryV2, state: &GameStateV2, action_idx: usize) -> Self {
        Self::from_state_action_with_order(reg, state, action_idx, false)
    }

    #[cfg(test)]
    #[inline]
    fn from_state_action_with_order(
        reg: &RegistryV2,
        state: &GameStateV2,
        action_idx: usize,
        include_run_occ: bool,
    ) -> Self {
        Self::from_state_action_with_order_and_sub(reg, state, action_idx, include_run_occ, 0)
    }

    #[inline]
    fn from_state_action_with_order_and_sub(
        reg: &RegistryV2,
        state: &GameStateV2,
        action_idx: usize,
        include_run_occ: bool,
        sub_target: u8,
    ) -> Self {
        let actor = state.current_actor().unwrap_or(0) as usize & 1;
        let p = &state.players[actor];
        match action_idx {
            IDX_SWITCH_BASE..IDX_SKILL_BASE => {
                let slot = action_idx - IDX_SWITCH_BASE;
                let didx = p.characters.get(slot).map_or(slot as u16, |c| c.def_idx);
                Self::pack(0, didx, 0, 0)
            }
            IDX_SKILL_BASE..IDX_PLAY_BASE => {
                let slot = action_idx - IDX_SKILL_BASE;
                let sidx = Self::visible_skill_idx(reg, p, slot);
                Self::pack_full(1, sidx, slot as u8, 0, sub_target, 0, false, false, 0)
            }
            IDX_TECHNIQUE => {
                let mut tech_sidx = INVALID_SKILL;
                if let Some(act_slot) = p.active_slot()
                    && let Some(ch) = p.characters.get(act_slot)
                {
                    for ce in ch.entities.as_slice() {
                        let ts = reg.entities[ce.def_idx as usize].technique_skill;
                        if ts != INVALID_SKILL {
                            tech_sidx = ts;
                            break;
                        }
                    }
                }
                Self::pack_full(2, tech_sidx, 0, 0, sub_target, 0, false, false, 0)
            }
            IDX_PLAY_BASE..IDX_TUNE_BASE => {
                let rel = action_idx - IDX_PLAY_BASE;
                let hand_idx = rel / PLAY_TARGETS_PER_CARD;
                let target_slot = (rel % PLAY_TARGETS_PER_CARD) as u8;
                if let Some(hc) = p.hands.as_slice().get(hand_idx) {
                    let att_sig = Self::hand_card_att_sig(p, hc.uid);
                    let run_occ = if include_run_occ {
                        Self::hand_card_run_occ(p, hand_idx)
                    } else {
                        0
                    };
                    let vars_sig = Self::hand_card_vars_sig(&hc.vars);
                    Self::pack_full(
                        3,
                        hc.def_idx,
                        target_slot,
                        att_sig,
                        sub_target,
                        run_occ,
                        hc.not_initial,
                        hc.is_revealed,
                        vars_sig,
                    )
                } else {
                    Self::pack(3, INVALID_DEF & 0xFFF, target_slot, hand_idx as u16)
                }
            }
            IDX_TUNE_BASE..IDX_DECLARE_END => {
                let hand_idx = action_idx - IDX_TUNE_BASE;
                if let Some(hc) = p.hands.as_slice().get(hand_idx) {
                    let att_sig = Self::hand_card_att_sig(p, hc.uid);
                    let run_occ = if include_run_occ {
                        Self::hand_card_run_occ(p, hand_idx)
                    } else {
                        0
                    };
                    let vars_sig = Self::hand_card_vars_sig(&hc.vars);
                    Self::pack_full(
                        4,
                        hc.def_idx,
                        0,
                        att_sig,
                        0,
                        run_occ,
                        hc.not_initial,
                        hc.is_revealed,
                        vars_sig,
                    )
                } else {
                    Self::pack(4, INVALID_DEF & 0xFFF, 0, hand_idx as u16)
                }
            }
            IDX_DECLARE_END => Self::pack(5, 0, 0, 0),
            IDX_MULLIGAN_BASE..IDX_REROLL_BASE => {
                Self::pack(6, (action_idx - IDX_MULLIGAN_BASE) as u16, 0, 0)
            }
            IDX_REROLL_BASE..IDX_SELECT_BASE => {
                Self::pack(6, (action_idx - IDX_REROLL_BASE) as u16, 1, 0)
            }
            IDX_SELECT_BASE..IDX_TECHNIQUE => {
                let choice_idx = action_idx - IDX_SELECT_BASE;
                match state.waiting {
                    WaitingV2::SelectCard { candidates, .. } => {
                        let didx = candidates.get(choice_idx).copied().unwrap_or(INVALID_DEF);
                        Self::pack(7, didx, 0, 0)
                    }
                    _ => Self::pack(7, choice_idx as u16, 1, 0),
                }
            }
            _ => Self::pack(7, action_idx as u16, 7, 0),
        }
    }
}

/// Exhaustive root decision kind isolating Action-root heuristics from non-Action roots
/// (protects `DeathSwitch`, `SelectCard`, `SelectOption`, `InitActives`, `Mulligan`, and `Reroll`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootKind {
    Action,
    InitActives,
    DeathSwitch,
    SelectCard,
    SelectOption,
    Mulligan,
    Reroll,
}

#[deny(clippy::wildcard_enum_match_arm)]
impl RootKind {
    #[inline]
    const fn from_waiting(w: WaitingV2) -> Self {
        match w {
            WaitingV2::Action { .. } | WaitingV2::GameOver => Self::Action,
            WaitingV2::ChooseActive { is_init: true, .. } => Self::InitActives,
            WaitingV2::ChooseActive { is_init: false, .. } => Self::DeathSwitch,
            WaitingV2::SelectCard { .. } => Self::SelectCard,
            WaitingV2::SelectOption { .. } => Self::SelectOption,
            WaitingV2::SwitchHands { .. } => Self::Mulligan,
            WaitingV2::RerollDice { .. } => Self::Reroll,
        }
    }

    #[inline]
    const fn is_stochastic_root(self) -> bool {
        match self {
            Self::Mulligan | Self::Reroll => true,
            Self::Action
            | Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption => false,
        }
    }

    #[inline]
    const fn allows_nucleus_pruning(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_ood_tail(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_high_var_penalty(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_def_guard(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_lethal_dfs(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_voi_probe_commit(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_sibling_tie_stop(self) -> bool {
        match self {
            Self::Action => true,
            Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption
            | Self::Mulligan
            | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_high_conf_stop(self) -> bool {
        match self {
            Self::Action | Self::DeathSwitch | Self::SelectCard | Self::SelectOption => true,
            Self::InitActives | Self::Mulligan | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_quantal_eps_pool(self) -> bool {
        match self {
            Self::Action
            | Self::InitActives
            | Self::DeathSwitch
            | Self::SelectCard
            | Self::SelectOption => true,
            Self::Mulligan | Self::Reroll => false,
        }
    }

    #[inline]
    const fn allows_particle_carryover(self) -> bool {
        match self {
            Self::Action | Self::DeathSwitch | Self::SelectCard | Self::SelectOption => true,
            Self::InitActives | Self::Mulligan | Self::Reroll => false,
        }
    }

    #[inline]
    const fn is_exit_policy_valid_root(self) -> bool {
        match self {
            Self::Action | Self::DeathSwitch | Self::SelectCard | Self::SelectOption => true,
            Self::InitActives | Self::Mulligan | Self::Reroll => false,
        }
    }

    #[inline]
    const fn prior_floor(self) -> f32 {
        match self {
            Self::Mulligan | Self::Reroll => 0.022,
            Self::InitActives => 0.010,
            Self::Action | Self::DeathSwitch | Self::SelectCard | Self::SelectOption => 0.006,
        }
    }

    #[inline]
    fn budget_cap(self, raw_budget: usize) -> usize {
        match self {
            Self::Mulligan | Self::Reroll => raw_budget.min(1024),
            Self::InitActives | Self::DeathSwitch => raw_budget.min(1536),
            Self::SelectCard | Self::SelectOption => raw_budget.min(2048),
            Self::Action => raw_budget,
        }
    }

    #[inline]
    const fn resamples_rng(self) -> bool {
        match self {
            Self::InitActives | Self::Mulligan | Self::Reroll => true,
            Self::Action | Self::DeathSwitch | Self::SelectCard | Self::SelectOption => false,
        }
    }
}

#[inline]
const fn waiting_kind_tag(w: WaitingV2) -> u8 {
    match w {
        WaitingV2::GameOver => 0,
        WaitingV2::SwitchHands { .. } => 1,
        WaitingV2::ChooseActive { is_init: false, .. } => 2,
        WaitingV2::ChooseActive { is_init: true, .. } => 3,
        WaitingV2::RerollDice { .. } => 4,
        WaitingV2::Action { .. } => 5,
        WaitingV2::SelectCard { .. } => 6,
        WaitingV2::SelectOption { .. } => 7,
    }
}

#[inline]
const fn outcome_bucket_key(state: &GameStateV2) -> u16 {
    let next_actor = match state.current_actor() {
        Some(a) => a as u16,
        None => 255,
    };
    (next_actor << 8) | (waiting_kind_tag(state.waiting) as u16)
}

/// Returns true if any publicly visible entity (or observer's own hand, and optionally
/// observer's own draw pile) can trigger a deterministic hand-order-sensitive effect.
/// Zero hidden-info leak: NEVER inspects opponent's `hands` or `pile`.
fn has_visible_hand_order_effect(
    reg: &RegistryV2,
    state: &GameStateV2,
    observer: u8,
    include_pile: bool,
) -> bool {
    for p in &state.players {
        for ch in &p.characters {
            if !ch.uid.is_some() {
                continue;
            }
            if let Some(cd) = reg.characters.get(usize::from(ch.def_idx))
                && cd.hand_order_sensitive
            {
                return true;
            }
            for ce in ch.entities.as_slice() {
                if let Some(ed) = reg.entities.get(usize::from(ce.def_idx))
                    && ed.hand_order_sensitive
                {
                    return true;
                }
            }
        }
        for cs in p.combat_statuses.as_slice() {
            if let Some(ed) = reg.entities.get(usize::from(cs.def_idx))
                && ed.hand_order_sensitive
            {
                return true;
            }
        }
        for sp in p.supports.as_slice() {
            if let Some(ed) = reg.entities.get(usize::from(sp.def_idx))
                && ed.hand_order_sensitive
            {
                return true;
            }
        }
        for sm in p.summons.as_slice() {
            if let Some(ed) = reg.entities.get(usize::from(sm.def_idx))
                && ed.hand_order_sensitive
            {
                return true;
            }
        }
    }
    let me_p = &state.players[(observer & 1) as usize];
    for hc in me_p.hands.as_slice() {
        if let Some(ed) = reg.entities.get(usize::from(hc.def_idx))
            && ed.hand_order_sensitive
        {
            return true;
        }
    }
    if include_pile {
        for pc in me_p.pile.as_slice() {
            if let Some(ed) = reg.entities.get(usize::from(pc.def_idx))
                && ed.hand_order_sensitive
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
#[inline]
fn semantic_move_key_for_node(
    reg: &RegistryV2,
    state: &GameStateV2,
    action_idx: usize,
    is_opp_node: bool,
    hand_order_live: bool,
) -> SemanticMoveKey {
    semantic_move_key_for_node_sub(reg, state, action_idx, is_opp_node, hand_order_live, 0)
}

#[inline]
fn semantic_move_key_for_node_sub(
    reg: &RegistryV2,
    state: &GameStateV2,
    action_idx: usize,
    is_opp_node: bool,
    hand_order_live: bool,
    sub_target: u8,
) -> SemanticMoveKey {
    if is_opp_node && (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&action_idx) {
        opp_tune_bucket_key(reg, state, action_idx)
    } else {
        SemanticMoveKey::from_state_action_with_order_and_sub(
            reg,
            state,
            action_idx,
            !is_opp_node && hand_order_live,
            sub_target,
        )
    }
}

#[inline]
const fn stochastic_chance_seed(root_seed: u32, chance_slot: u8) -> u32 {
    let mut x = root_seed ^ (chance_slot as u32).wrapping_mul(0x9E37_79B1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    if x == 0 { 1 } else { x }
}

#[inline]
fn player_pile_hand_sig(p: &retaim_core::v2::state::PlayerStateV2) -> (usize, Option<u16>, u16) {
    let mut pile_xor = 0u16;
    for pc in p.pile.as_slice() {
        pile_xor ^= pc.uid.0;
    }
    (
        p.pile.len(),
        p.pile.as_slice().last().map(|c| c.uid.0),
        pile_xor,
    )
}

#[inline]
const fn child_route_key_stoch(
    outcome_key: u16,
    next_actor: u8,
    root_actor: u8,
    parent_particle_id: u8,
    particle_id: u8,
    force_particle: bool,
) -> (u64, u8) {
    let child_pid =
        if force_particle || next_actor != root_actor || parent_particle_id != SHARED_PARTICLE {
            particle_id
        } else {
            SHARED_PARTICLE
        };
    ((outcome_key as u64) | ((child_pid as u64) << 16), child_pid)
}

#[cfg(test)]
#[inline]
const fn child_route_key(
    outcome_key: u16,
    next_actor: u8,
    root_actor: u8,
    parent_particle_id: u8,
    particle_id: u8,
) -> (u64, u8) {
    child_route_key_stoch(
        outcome_key,
        next_actor,
        root_actor,
        parent_particle_id,
        particle_id,
        false,
    )
}

/// Flat arena entry storing one outcome child edge for a `SoEdge`.
/// Supports arbitrarily many `(outcome_key, particle_id)` or merged observer DAG keys.
#[derive(Clone, Copy, Debug)]
struct SoChild {
    route_key: u64,
    node_idx: i32,
    next_child: i32, // -1 = end of linked child list for owning `SoEdge`
}

#[derive(Clone, Copy)]
struct SoEdge {
    key: SemanticMoveKey,
    action_idx: u8, // Representative legal action index (highest-prior for collapsed opp tuning, else lowest)
    sub_target: u8, // `1..=4` for `MULTI_RL_TARGET` actions; `0` otherwise
    prior: f32,
    prior_count: u16,
    visits: u32,
    in_flight: u16,
    avail_count: u32,
    value_sum: f32,
    first_child: i32, // -1 = no children yet; index into `SoTree::children`
    next_edge: i32,   // -1 = end of linked edge list for owning `SoNode`
}

#[derive(Clone, Copy)]
struct SoNode {
    actor: u8,
    particle_id: u8, // `SHARED_PARTICLE` for shared observer nodes; `0..K` for partitioned opp subtrees
    expanded: bool,
    in_flight_expand: bool,
    is_action_prompt: bool,
    round: u16,
    eval_value: f32,
    first_edge: i32,
    /// Strictly public infoset hash (`0` = unset; populated only when `na_st_mpc_rho > 0.0`).
    pub_infoset_hash: u64,
}

impl SoNode {
    fn new(actor: u8) -> Self {
        Self::new_with_particle(actor, SHARED_PARTICLE)
    }

    fn new_with_particle(actor: u8, particle_id: u8) -> Self {
        Self {
            actor,
            particle_id,
            expanded: false,
            in_flight_expand: false,
            is_action_prompt: false,
            round: 0,
            eval_value: 0.0,
            first_edge: -1,
            pub_infoset_hash: 0,
        }
    }
}

struct SoTree {
    nodes: Vec<SoNode>,
    edges: Vec<SoEdge>,
    children: Vec<SoChild>,
    /// Public infoset index grouping particle-partitioned observer nodes for NA-ST-MPC
    /// (remains empty with zero allocation when `na_st_mpc_rho == 0.0`).
    infoset_nodes: HashMap<u64, Vec<usize>>,
    /// Global Public-Obs Observer Merge DAG table (empty with zero allocation when disabled).
    /// NEVER stores opponent nodes (`next_actor != root_actor`), preserving `opp_unseen_appended == 0`.
    obs_dag_table: HashMap<u64, usize>,
}

/// Group all legal bits in `bits` by semantic key, summing softmax probabilities across
/// duplicate unattached cards. On opponent-acting nodes (`is_opp_node == true`), collapses
/// `ElementalTuning` bits (`57..67`) into semantic tune buckets via `opp_tune_bucket_key`
/// (normal tuning collapses to `OPP_TUNE_COLLAPSED_KEY`; Empowerment `206` Omni yield and
/// Narwhal `122041` cost-sensitive tuning stay split), each keeping its highest-prior legal
/// tuning action index; elsewhere keeps the lowest legal `action_idx`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn build_semantic_groups_game(
    reg: &RegistryV2,
    game: Option<&GameV2>,
    state: &GameStateV2,
    bits: u128,
    log_probs_row: &[f32],
    is_opp_node: bool,
    out: &mut [(SemanticMoveKey, u8, u8, f32); MAX_SEMANTIC_EDGES],
) -> usize {
    let mut max_lp = f32::NEG_INFINITY;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let lp = log_probs_row[a];
        if lp.is_finite() && lp > max_lp {
            max_lp = lp;
        }
    }
    let mut sum = 0.0f32;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let lp = log_probs_row[a];
        if lp.is_finite() && max_lp.is_finite() {
            sum += (lp - max_lp).exp();
        }
    }
    let total_bits = bits.count_ones() as usize;
    let actor = state.current_actor().unwrap_or(0);
    let hand_order_live = !is_opp_node && has_visible_hand_order_effect(reg, state, actor, true);
    let has_multi = game.is_some_and(|g| g.has_multi_rl_target_action(reg, actor));
    let mut n_groups = 0usize;
    let mut best_tune_p = [f32::NEG_INFINITY; MAX_SEMANTIC_EDGES];
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let lp = log_probs_row[a];
        let p = if sum.is_finite() && sum > 0.0 && lp.is_finite() && max_lp.is_finite() {
            (lp - max_lp).exp() / sum
        } else if total_bits > 0 {
            1.0 / (total_bits as f32)
        } else {
            0.0
        };
        let mut subs = [0u8; 4];
        let n_subs = if has_multi {
            game.map_or(0, |g| {
                g.legal_sub_targets_for_rl_action(reg, actor, a, &mut subs)
            })
        } else {
            0
        };
        if n_subs >= 1 {
            let p_split = p / (n_subs as f32);
            for &sub in &subs[..n_subs] {
                let key = semantic_move_key_for_node_sub(
                    reg,
                    state,
                    a,
                    is_opp_node,
                    hand_order_live,
                    sub,
                );
                if let Some(existing) = out[..n_groups].iter_mut().find(|g| g.0 == key) {
                    existing.3 += p_split;
                } else if n_groups < MAX_SEMANTIC_EDGES {
                    out[n_groups] = (key, a as u8, sub, p_split);
                    n_groups += 1;
                }
            }
            continue;
        }
        let key = semantic_move_key_for_node_sub(reg, state, a, is_opp_node, hand_order_live, 0);
        if let Some(pos) = out[..n_groups].iter().position(|g| g.0 == key) {
            out[pos].3 += p;
            if is_opp_node && is_opp_tune_bucket(key) && p > best_tune_p[pos] {
                best_tune_p[pos] = p;
                out[pos].1 = a as u8;
            }
        } else if n_groups < MAX_SEMANTIC_EDGES {
            if is_opp_node && is_opp_tune_bucket(key) {
                best_tune_p[n_groups] = p;
            }
            out[n_groups] = (key, a as u8, 0, p);
            n_groups += 1;
        }
    }
    n_groups
}

/// Zero-alloc lookup table mapping each legal semantic key in `game` to `(action_idx, sub_target)`.
#[inline]
fn build_legal_semantic_reps_game(
    reg: &RegistryV2,
    game: &GameV2,
    bits: u128,
    is_opp_node: bool,
    out: &mut [(SemanticMoveKey, u8, u8); MAX_SEMANTIC_EDGES],
) -> usize {
    let state = &game.state;
    let actor = state.current_actor().unwrap_or(0);
    let hand_order_live = !is_opp_node && has_visible_hand_order_effect(reg, state, actor, true);
    let has_multi = game.has_multi_rl_target_action(reg, actor);
    let mut n = 0usize;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let mut subs = [0u8; 4];
        let n_subs = if has_multi {
            game.legal_sub_targets_for_rl_action(reg, actor, a, &mut subs)
        } else {
            0
        };
        if n_subs >= 1 {
            for &sub in &subs[..n_subs] {
                let key = semantic_move_key_for_node_sub(
                    reg,
                    state,
                    a,
                    is_opp_node,
                    hand_order_live,
                    sub,
                );
                if !out[..n].iter().any(|&(k, _, _)| k == key) && n < MAX_SEMANTIC_EDGES {
                    out[n] = (key, a as u8, sub);
                    n += 1;
                }
            }
            continue;
        }
        let key = semantic_move_key_for_node_sub(reg, state, a, is_opp_node, hand_order_live, 0);
        if !out[..n].iter().any(|&(k, _, _)| k == key) && n < MAX_SEMANTIC_EDGES {
            out[n] = (key, a as u8, 0);
            n += 1;
        }
    }
    n
}

#[cfg(test)]
#[inline]
fn build_legal_semantic_reps(
    reg: &RegistryV2,
    state: &GameStateV2,
    bits: u128,
    is_opp_node: bool,
    out: &mut [(SemanticMoveKey, u8); ACTION_SPACE_SIZE],
) -> usize {
    let hand_order_live = !is_opp_node
        && has_visible_hand_order_effect(reg, state, state.current_actor().unwrap_or(0), true);
    let mut n = 0usize;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let key = semantic_move_key_for_node_sub(reg, state, a, is_opp_node, hand_order_live, 0);
        if !out[..n].iter().any(|&(k, _)| k == key) && n < ACTION_SPACE_SIZE {
            out[n] = (key, a as u8);
            n += 1;
        }
    }
    n
}

impl SoTree {
    fn new(root_actor: u8, capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(SoNode::new(root_actor));
        Self {
            nodes,
            edges: Vec::with_capacity(capacity * 10),
            children: Vec::with_capacity(capacity),
            infoset_nodes: HashMap::new(),
            obs_dag_table: HashMap::new(),
        }
    }

    #[inline]
    fn register_observer_infoset(&mut self, node_idx: usize, infoset_hash: u64) {
        if self.nodes[node_idx].pub_infoset_hash == 0 {
            let h = infoset_hash.max(1);
            self.nodes[node_idx].pub_infoset_hash = h;
            self.infoset_nodes.entry(h).or_default().push(node_idx);
        }
    }

    /// Compute Rescued NA-ST-MPC Dual Progressive Hedging selection deltas
    /// `-rho * (pi_tilde^(p)(a) - pi_bar(a))` across particle-partitioned observer nodes
    /// sharing `node_idx`'s strictly public `pub_infoset_hash`.
    /// Activates only when `>= 4` particles sharing the infoset have `visits >= 3`.
    fn compute_na_st_mpc_deltas(
        &self,
        node_idx: usize,
        legal_reps: &[(SemanticMoveKey, u8, u8)],
        rho: f32,
        out_deltas: &mut [f32; MAX_SEMANTIC_EDGES],
    ) -> bool {
        let n_reps = legal_reps.len();
        if !rho.is_finite() || rho <= 0.0 || n_reps < 2 {
            return false;
        }
        let ih = self.nodes[node_idx].pub_infoset_hash;
        if ih == 0 {
            return false;
        }
        let Some(group) = self.infoset_nodes.get(&ih) else {
            return false;
        };
        if group.len() < 4 {
            return false;
        }
        let cur_pid = self.nodes[node_idx].particle_id as usize;
        if cur_pid >= MAX_PARTICLES {
            return false;
        }
        let mut pid_visits = [0u32; MAX_PARTICLES];
        for &ni in group {
            let nd = &self.nodes[ni];
            if !nd.expanded || (nd.particle_id as usize) >= MAX_PARTICLES {
                continue;
            }
            let pid = nd.particle_id as usize;
            let mut ei = nd.first_edge;
            while ei >= 0 {
                let e = &self.edges[ei as usize];
                pid_visits[pid] = pid_visits[pid].saturating_add(e.visits);
                ei = e.next_edge;
            }
        }
        let q_count = pid_visits.iter().filter(|&&v| v >= 3).count();
        if q_count < 4 {
            return false;
        }

        let mut pi_bar = [0.0f32; MAX_SEMANTIC_EDGES];
        let mut pi_cur = [0.0f32; MAX_SEMANTIC_EDGES];
        let inv_n_reps = 1.0 / (n_reps as f32);
        for (pid, &tot_v) in pid_visits.iter().enumerate() {
            if tot_v < 3 && pid != cur_pid {
                continue;
            }
            let mut n_a = [0u32; MAX_SEMANTIC_EDGES];
            let mut p_a = [0.0f32; MAX_SEMANTIC_EDGES];
            let mut n_tot = 0u32;
            let mut p_tot = 0.0f32;
            for &ni in group {
                let nd = &self.nodes[ni];
                if !nd.expanded || nd.particle_id as usize != pid {
                    continue;
                }
                let mut ei = nd.first_edge;
                while ei >= 0 {
                    let e = &self.edges[ei as usize];
                    if let Some(r) = legal_reps.iter().position(|&(k, _, _)| k == e.key) {
                        n_a[r] = n_a[r].saturating_add(e.visits);
                        n_tot = n_tot.saturating_add(e.visits);
                        if e.prior.is_finite() && e.prior > 0.0 {
                            p_a[r] += e.prior;
                            p_tot += e.prior;
                        }
                    }
                    ei = e.next_edge;
                }
            }
            let denom = (n_tot as f32) + 4.0;
            for r in 0..n_reps {
                let prior_r = if p_tot > 0.0 {
                    p_a[r] / p_tot
                } else {
                    inv_n_reps
                };
                let pi_r = ((n_a[r] as f32) + 4.0 * prior_r) / denom;
                if tot_v >= 3 {
                    pi_bar[r] += pi_r;
                }
                if pid == cur_pid {
                    pi_cur[r] = pi_r;
                }
            }
        }
        let inv_q = 1.0 / (q_count as f32);
        for r in 0..n_reps {
            let consensus = pi_bar[r] * inv_q;
            out_deltas[r] = -rho * (pi_cur[r] - consensus);
        }
        true
    }

    #[inline]
    fn get_or_insert_child(
        &mut self,
        edge_idx: usize,
        route_key: u64,
        next_actor: u8,
        child_pid: u8,
    ) -> (usize, bool) {
        let mut cur = self.edges[edge_idx].first_child;
        while cur >= 0 {
            let ch = &self.children[cur as usize];
            if ch.route_key == route_key {
                return (ch.node_idx as usize, false);
            }
            cur = ch.next_child;
        }
        let node_idx = self.nodes.len();
        let mut node = SoNode::new_with_particle(next_actor, child_pid);
        node.in_flight_expand = true;
        self.nodes.push(node);

        let ci = self.children.len() as i32;
        let prev_head = self.edges[edge_idx].first_child;
        self.children.push(SoChild {
            route_key,
            node_idx: node_idx as i32,
            next_child: prev_head,
        });
        self.edges[edge_idx].first_child = ci;
        (node_idx, true)
    }

    /// Merge observer nodes sharing an identical strictly-public `obs_merge_key` into a DAG
    /// with a zero-alloc cycle guard against `path`. Opponent nodes NEVER enter this table.
    #[inline]
    fn get_or_merge_observer_child(
        &mut self,
        parent_edge: usize,
        mkey: u64,
        okey: u16,
        next_actor: u8,
        particle_id: u8,
        path: &[(usize, usize)],
    ) -> (usize, bool) {
        let dag_rkey = mkey | (1u64 << 63);
        if let Some(&cand_node) = self.obs_dag_table.get(&mkey)
            && cand_node < self.nodes.len()
            && self.nodes[cand_node].actor == next_actor
        {
            if cand_node == 0 || path.iter().any(|&(ni, _)| ni == cand_node) {
                let priv_rkey = (okey as u64) | ((particle_id as u64) << 16);
                return self.get_or_insert_child(parent_edge, priv_rkey, next_actor, particle_id);
            }
            let mut cur = self.edges[parent_edge].first_child;
            let mut already_linked = false;
            while cur >= 0 {
                let ch = &self.children[cur as usize];
                if ch.route_key == dag_rkey && ch.node_idx as usize == cand_node {
                    already_linked = true;
                    break;
                }
                cur = ch.next_child;
            }
            if !already_linked {
                let ci = self.children.len() as i32;
                let prev_head = self.edges[parent_edge].first_child;
                self.children.push(SoChild {
                    route_key: dag_rkey,
                    node_idx: cand_node as i32,
                    next_child: prev_head,
                });
                self.edges[parent_edge].first_child = ci;
            }
            return (cand_node, false);
        }
        let node_idx = self.nodes.len();
        let mut node = SoNode::new_with_particle(next_actor, SHARED_PARTICLE);
        node.in_flight_expand = true;
        self.nodes.push(node);
        self.obs_dag_table.insert(mkey, node_idx);
        let ci = self.children.len() as i32;
        let prev_head = self.edges[parent_edge].first_child;
        self.children.push(SoChild {
            route_key: dag_rkey,
            node_idx: node_idx as i32,
            next_child: prev_head,
        });
        self.edges[parent_edge].first_child = ci;
        (node_idx, true)
    }

    #[inline]
    fn best_child_for_pv(&self, edge_idx: usize) -> i32 {
        let mut best_child = -1i32;
        let mut best_visits = 0u32;
        let mut cur = self.edges[edge_idx].first_child;
        while cur >= 0 {
            let ch = &self.children[cur as usize];
            let c = ch.node_idx;
            if c >= 0 {
                let mut sum_v = 0u32;
                let mut ei = self.nodes[c as usize].first_edge;
                while ei >= 0 {
                    let e = &self.edges[ei as usize];
                    sum_v = sum_v.saturating_add(e.visits);
                    ei = e.next_edge;
                }
                if best_child < 0 || sum_v > best_visits {
                    best_child = c;
                    best_visits = sum_v;
                }
            }
            cur = ch.next_child;
        }
        best_child
    }

    fn has_edge_key(&self, node_idx: usize, key: SemanticMoveKey) -> bool {
        let mut cur = self.nodes[node_idx].first_edge;
        while cur >= 0 {
            let e = &self.edges[cur as usize];
            if e.key == key {
                return true;
            }
            cur = e.next_edge;
        }
        false
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn expand_node(
        &mut self,
        node_idx: usize,
        actor: u8,
        reg: &RegistryV2,
        state: &GameStateV2,
        log_probs_row: &[f32],
        bits: u128,
        eval_value: f32,
    ) {
        self.expand_node_inner(
            node_idx,
            actor,
            reg,
            None,
            state,
            log_probs_row,
            bits,
            eval_value,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_node_game(
        &mut self,
        node_idx: usize,
        actor: u8,
        reg: &RegistryV2,
        game: &GameV2,
        log_probs_row: &[f32],
        bits: u128,
        eval_value: f32,
    ) {
        self.expand_node_inner(
            node_idx,
            actor,
            reg,
            Some(game),
            &game.state,
            log_probs_row,
            bits,
            eval_value,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_node_inner(
        &mut self,
        node_idx: usize,
        actor: u8,
        reg: &RegistryV2,
        game: Option<&GameV2>,
        state: &GameStateV2,
        log_probs_row: &[f32],
        bits: u128,
        eval_value: f32,
    ) {
        let was_expanded = self.nodes[node_idx].expanded;
        let is_opp_node = actor != self.nodes[0].actor;
        if was_expanded && (self.nodes[node_idx].actor != actor || is_opp_node) {
            // Partitioned opponent nodes expand exactly ONCE with full normalized policy priors.
            self.nodes[node_idx].in_flight_expand = false;
            return;
        }
        let mut groups = [(SemanticMoveKey(0), 0u8, 0u8, 0.0f32); MAX_SEMANTIC_EDGES];
        let n_groups = build_semantic_groups_game(
            reg,
            game,
            state,
            bits,
            log_probs_row,
            is_opp_node,
            &mut groups,
        );
        let mut head = self.nodes[node_idx].first_edge;
        let mut added = false;
        for &(key, rep_a, sub_target, prior_sum) in &groups[..n_groups] {
            if was_expanded && self.has_edge_key(node_idx, key) {
                continue;
            }
            let ei = self.edges.len() as i32;
            self.edges.push(SoEdge {
                key,
                action_idx: rep_a,
                sub_target,
                prior: prior_sum,
                prior_count: 1,
                visits: 0,
                in_flight: 0,
                avail_count: 0,
                value_sum: 0.0,
                first_child: -1,
                next_edge: head,
            });
            head = ei;
            added = true;
        }
        if added || !was_expanded {
            let node = &mut self.nodes[node_idx];
            node.first_edge = head;
            node.in_flight_expand = false;
            if !was_expanded {
                node.actor = actor;
                node.round = state.round;
                node.is_action_prompt = matches!(state.waiting, WaitingV2::Action { .. });
                node.eval_value = if eval_value.is_finite() {
                    eval_value.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                node.expanded = true;
            }
        } else {
            self.nodes[node_idx].in_flight_expand = false;
        }
    }

    /// Find root edge index for representative `action_idx`.
    #[cfg(test)]
    fn find_root_edge(&self, action_idx: usize) -> Option<usize> {
        let mut cur = self.nodes[0].first_edge;
        while cur >= 0 {
            let ei = cur as usize;
            if self.edges[ei].action_idx as usize == action_idx {
                return Some(ei);
            }
            cur = self.edges[ei].next_edge;
        }
        None
    }

    /// Step a determinized world from a chosen root edge down through the SO-ISMCTS tree
    /// using `SemanticMoveKey` matching and flat-arena `(outcome_key, particle_id)` routing.
    #[cfg(test)]
    fn descend_from_root_edge(
        &mut self,
        reg: &RegistryV2,
        det_game: GameV2,
        root_edge_idx: usize,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
    ) -> (Option<usize>, GameV2, u8, Option<f32>) {
        self.descend_from_root_edge_with_particle(reg, det_game, root_edge_idx, 0, c_puct, path)
    }

    #[cfg(test)]
    fn descend_from_root_edge_with_particle(
        &mut self,
        reg: &RegistryV2,
        mut det_game: GameV2,
        root_edge_idx: usize,
        particle_id: u8,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
    ) -> (Option<usize>, GameV2, u8, Option<f32>) {
        let mut dummy_stats = SearchStats::default();
        let root_round = det_game.state.round;
        let (leaf_node, actor, term_opt, _bits) = self
            .descend_from_root_edge_inner(
                reg,
                &mut det_game,
                root_edge_idx,
                particle_id,
                c_puct,
                path,
                false,
                false,
                false,
                root_round,
                false,
                0.0,
                false,
                &mut dummy_stats,
            )
            .expect("skip_in_flight_expand=false never skips");
        (leaf_node, det_game, actor, term_opt)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn descend_from_root_edge_inner(
        &mut self,
        reg: &RegistryV2,
        det_game: &mut GameV2,
        root_edge_idx: usize,
        particle_id: u8,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
        skip_in_flight_expand: bool,
        resample_rng_per_wave: bool,
        rpo_mcts: bool,
        root_round: u16,
        mg_round_cutoff: bool,
        na_st_mpc_rho: f32,
        public_obs_merge: bool,
        stats: &mut SearchStats,
    ) -> Option<(Option<usize>, u8, Option<f32>, u128)> {
        self.descend_from_root_edge_inner_with_chance_slot(
            reg,
            det_game,
            root_edge_idx,
            particle_id,
            None,
            c_puct,
            path,
            skip_in_flight_expand,
            resample_rng_per_wave,
            rpo_mcts,
            root_round,
            mg_round_cutoff,
            na_st_mpc_rho,
            public_obs_merge,
            stats,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn descend_from_root_edge_inner_with_chance_slot(
        &mut self,
        reg: &RegistryV2,
        det_game: &mut GameV2,
        root_edge_idx: usize,
        particle_id: u8,
        chance_slot: Option<u8>,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
        skip_in_flight_expand: bool,
        resample_rng_per_wave: bool,
        rpo_mcts: bool,
        root_round: u16,
        mg_round_cutoff: bool,
        na_st_mpc_rho: f32,
        public_obs_merge: bool,
        stats: &mut SearchStats,
    ) -> Option<(Option<usize>, u8, Option<f32>, u128)> {
        path.clear();
        let root_actor = self.nodes[0].actor;
        let root_act_idx = self.edges[root_edge_idx].action_idx as usize;
        let root_sub_target = self.edges[root_edge_idx].sub_target;
        self.edges[root_edge_idx].avail_count += 1;
        path.push((0, root_edge_idx));

        let pre_rng = det_game.state.rng;
        let pre_ph = player_pile_hand_sig(&det_game.state.players[(root_actor & 1) as usize]);
        let was_init_active = matches!(
            det_game.state.waiting,
            WaitingV2::ChooseActive { is_init: true, .. }
        );
        if let Some(act) =
            Action::from_index(root_act_idx, det_game.state.waiting.is_choose_active())
        {
            det_game.step_rl_sub(reg, act, root_sub_target);
        }
        let mut cur_bits = advance_interior_forced_and_reroll(reg, det_game);
        let root_step_stoch = det_game.state.rng != pre_rng
            || player_pile_hand_sig(&det_game.state.players[(root_actor & 1) as usize]) != pre_ph;

        if det_game.state.is_terminal() {
            let tv = terminal_val_for(&det_game.state, root_actor);
            return Some((None, root_actor, Some(tv), 0));
        }

        let next_actor = det_game.state.current_actor().unwrap_or(0);
        if mg_round_cutoff && root_round >= 1 && det_game.state.round > root_round {
            return Some((None, next_actor, None, cur_bits));
        }

        let okey = outcome_bucket_key(&det_game.state);
        let (mut cur, created) = if let Some(cs) = chance_slot {
            // Decoupled CRN ring for stochastic roots (Phases 0-2): route BOTH observer and
            // opponent children by `(okey, pid, chance_slot)` with `child_pid = pid != SHARED_PARTICLE`.
            let mut rkey = if public_obs_merge && next_actor != root_actor {
                let priv_h =
                    opp_private_route_hash(det_game, next_actor, cur_bits, !resample_rng_per_wave);
                let base_rkey =
                    u64::from(okey) | (u64::from(particle_id) << 16) | (u64::from(cs) << 32);
                fnv1a_u64_mix(base_rkey, priv_h) & !(1u64 << 63)
            } else {
                u64::from(okey) | (u64::from(particle_id) << 16) | (u64::from(cs) << 32)
            };
            if was_init_active {
                let opp = ((root_actor & 1) ^ 1) as usize;
                let opp_slot = det_game.state.players[opp]
                    .active_slot()
                    .unwrap_or(0)
                    .min(2) as u64;
                if public_obs_merge && next_actor != root_actor {
                    rkey = fnv1a_u64_mix(rkey, (opp_slot + 1) << 24) & !(1u64 << 63);
                } else {
                    rkey |= (opp_slot + 1) << 24;
                }
            }
            self.get_or_insert_child(root_edge_idx, rkey, next_actor, particle_id)
        } else if public_obs_merge && next_actor == root_actor && !was_init_active {
            let mkey = obs_merge_key(reg, det_game, root_actor, cur_bits);
            let (node_idx, created) = self.get_or_merge_observer_child(
                root_edge_idx,
                mkey,
                okey,
                next_actor,
                particle_id,
                path,
            );
            if !created {
                stats.obs_dag_merges = stats.obs_dag_merges.saturating_add(1);
            }
            (node_idx, created)
        } else if public_obs_merge && next_actor != root_actor {
            let priv_h =
                opp_private_route_hash(det_game, next_actor, cur_bits, !resample_rng_per_wave);
            // Keep bit 63 = 0 so opponent route keys stay strictly disjoint from DAG observer keys (bit 63 = 1).
            let base_rkey = u64::from(okey) | (u64::from(particle_id) << 16);
            let mut rkey = fnv1a_u64_mix(base_rkey, priv_h) & !(1u64 << 63);
            if was_init_active {
                let opp = ((root_actor & 1) ^ 1) as usize;
                let opp_slot = det_game.state.players[opp]
                    .active_slot()
                    .unwrap_or(0)
                    .min(2) as u64;
                rkey = fnv1a_u64_mix(rkey, (opp_slot + 1) << 24) & !(1u64 << 63);
            }
            self.get_or_insert_child(root_edge_idx, rkey, next_actor, particle_id)
        } else {
            let (mut rkey, child_pid) = child_route_key_stoch(
                okey,
                next_actor,
                root_actor,
                SHARED_PARTICLE,
                particle_id,
                !resample_rng_per_wave && root_step_stoch,
            );
            if was_init_active {
                let opp = ((root_actor & 1) ^ 1) as usize;
                let opp_slot = det_game.state.players[opp]
                    .active_slot()
                    .unwrap_or(0)
                    .min(2) as u64;
                rkey |= (opp_slot + 1) << 24;
            }
            self.get_or_insert_child(root_edge_idx, rkey, next_actor, child_pid)
        };
        if created {
            return Some((Some(cur), next_actor, None, cur_bits));
        }

        let na_active = na_st_mpc_rho.is_finite() && na_st_mpc_rho > 0.0;
        let mut na_deltas = [0.0f32; MAX_SEMANTIC_EDGES];
        let mut legal_reps = [(SemanticMoveKey(0), 0u8, 0u8); MAX_SEMANTIC_EDGES];
        // Depth >= 1: SO-ISMCTS availability-weighted PUCT over semantic edges legal in THIS world
        for _ in 0..48 {
            let cur_actor = det_game.state.current_actor().unwrap_or(0);
            let cur_pid = self.nodes[cur].particle_id;
            let n_expanded = self.nodes[cur].expanded;
            if !n_expanded {
                if self.nodes[cur].actor != cur_actor {
                    return Some((None, cur_actor, None, cur_bits));
                }
                if skip_in_flight_expand && self.nodes[cur].in_flight_expand {
                    for &(_, ei) in path.iter() {
                        self.edges[ei].avail_count = self.edges[ei].avail_count.saturating_sub(1);
                    }
                    return None;
                }
                self.nodes[cur].in_flight_expand = true;
                return Some((Some(cur), cur_actor, None, cur_bits));
            }
            if self.nodes[cur].actor != cur_actor {
                return Some((None, cur_actor, None, cur_bits));
            }

            if cur_bits == 0 {
                return Some((None, cur_actor, Some(0.0), 0));
            }
            let is_opp_node = cur_actor != root_actor;
            let n_reps = build_legal_semantic_reps_game(
                reg,
                det_game,
                cur_bits,
                is_opp_node,
                &mut legal_reps,
            );
            // Single-pass edge walk to match legal semantic moves, bump `avail_count`, and
            // lazily append any unseen keys (should stay 0 on deterministic coherent particles).
            let mut matched = [-1i32; MAX_SEMANTIC_EDGES];
            let mut legal_avail_total = 0u32;
            let mut existing_legal_prior_sum = 0.0f32;
            let mut n_existing_legal = 0u32;
            let mut e_cursor = self.nodes[cur].first_edge;
            while e_cursor >= 0 {
                let ei = e_cursor as usize;
                let edge = &mut self.edges[ei];
                if let Some(r) = legal_reps[..n_reps]
                    .iter()
                    .position(|&(k, _, _)| k == edge.key)
                {
                    matched[r] = ei as i32;
                    edge.avail_count += 1;
                    legal_avail_total += edge.visits + u32::from(edge.in_flight);
                    if edge.prior.is_finite() && edge.prior > 0.0 {
                        existing_legal_prior_sum += edge.prior;
                        n_existing_legal += 1;
                    }
                }
                e_cursor = edge.next_edge;
            }
            let n_unseen = legal_reps[..n_reps]
                .iter()
                .enumerate()
                .filter(|&(r, _)| matched[r] < 0)
                .count();
            let (opp_base_unseen, non_opp_unseen) = if is_opp_node {
                let unseen_budget = if n_existing_legal > 0 && existing_legal_prior_sum > 0.0 {
                    (existing_legal_prior_sum * 0.25).clamp(0.01, 0.08)
                } else {
                    0.08
                };
                ((unseen_budget / (n_unseen.max(1) as f32)).min(0.04), 0.0)
            } else if n_existing_legal > 0 && existing_legal_prior_sum > 0.0 {
                let avg = existing_legal_prior_sum / (n_existing_legal as f32);
                let u = if resample_rng_per_wave {
                    avg.clamp(1e-4, 0.25)
                } else {
                    avg.clamp(1e-6, 0.01)
                };
                (0.0, u)
            } else if resample_rng_per_wave {
                (0.0, 0.08)
            } else {
                (0.0, 0.01)
            };
            let mut legal_prior_sum = existing_legal_prior_sum;
            let mut head = self.nodes[cur].first_edge;
            let mut appended = false;
            for (r, &(key, rep_a, rep_sub)) in legal_reps[..n_reps].iter().enumerate() {
                if matched[r] < 0 {
                    let edge_unseen_prior = if is_opp_node {
                        if is_opp_tune_bucket(key)
                            || (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&(rep_a as usize))
                        {
                            (opp_base_unseen * 0.3).min(0.005)
                        } else {
                            opp_base_unseen
                        }
                    } else {
                        non_opp_unseen
                    };
                    let ei = self.edges.len() as i32;
                    self.edges.push(SoEdge {
                        key,
                        action_idx: rep_a,
                        sub_target: rep_sub,
                        prior: edge_unseen_prior,
                        prior_count: 0,
                        visits: 0,
                        in_flight: 0,
                        avail_count: 1,
                        value_sum: 0.0,
                        first_child: -1,
                        next_edge: head,
                    });
                    head = ei;
                    matched[r] = ei;
                    legal_prior_sum += edge_unseen_prior;
                    appended = true;
                    if is_opp_node {
                        stats.opp_unseen_appended = stats.opp_unseen_appended.saturating_add(1);
                    } else {
                        stats.obs_unseen_appended = stats.obs_unseen_appended.saturating_add(1);
                    }
                }
            }
            if appended {
                self.nodes[cur].first_edge = head;
            }
            let na_used = if na_active && !is_opp_node && cur_pid != SHARED_PARTICLE {
                if self.nodes[cur].pub_infoset_hash == 0 {
                    let ih = pub_infoset_hash(reg, &det_game.state, root_actor);
                    self.register_observer_infoset(cur, ih);
                }
                self.compute_na_st_mpc_deltas(
                    cur,
                    &legal_reps[..n_reps],
                    na_st_mpc_rho,
                    &mut na_deltas,
                )
            } else {
                false
            };
            if na_used {
                stats.na_st_mpc_fired = stats.na_st_mpc_fired.saturating_add(1);
            }
            let fpu = (self.nodes[cur].eval_value - FPU_REDUCTION).clamp(-1.0, 1.0);
            let sqrt_n = ((legal_avail_total + 1) as f32).sqrt();

            let mut best_edge: Option<(usize, usize, u8)> = None; // (edge_idx, action_idx, sub_target)
            let mut best_score = f32::NEG_INFINITY;
            let mut rpo_used = false;
            if rpo_mcts && n_reps >= 2 {
                let mut q_arr = [0.0f32; MAX_SEMANTIC_EDGES];
                let mut p_arr = [0.0f32; MAX_SEMANTIC_EDGES];
                let mut pi_star = [0.0f32; MAX_SEMANTIC_EDGES];
                let mut eff_arr = [0u32; MAX_SEMANTIC_EDGES];
                let mut avail_arr = [1.0f32; MAX_SEMANTIC_EDGES];
                let mut total_eff: u32 = 0;
                for r in 0..n_reps {
                    let edge = &self.edges[matched[r] as usize];
                    let eff_visits = edge.visits + u32::from(edge.in_flight);
                    eff_arr[r] = eff_visits;
                    total_eff = total_eff.saturating_add(eff_visits);
                    q_arr[r] = if eff_visits > 0 {
                        (edge.value_sum - f32::from(edge.in_flight)) / (eff_visits as f32)
                    } else {
                        fpu
                    };
                    if na_used {
                        q_arr[r] += na_deltas[r];
                    }
                    p_arr[r] = if legal_prior_sum > 0.0 {
                        if edge.prior.is_finite() && edge.prior > 0.0 {
                            edge.prior / legal_prior_sum
                        } else {
                            0.0
                        }
                    } else {
                        1.0 / (n_reps as f32)
                    };
                    let avail_scale = ((edge.avail_count.max(1) as f32).sqrt()).min(sqrt_n);
                    avail_arr[r] = (avail_scale / sqrt_n.max(1.0)).clamp(0.05, 1.0);
                }
                let lambda_n = (c_puct * sqrt_n / (1.0 + total_eff as f32)).max(1e-3);
                if solve_chi2_rpo_policy(
                    &q_arr[..n_reps],
                    &p_arr[..n_reps],
                    lambda_n,
                    &mut pi_star[..n_reps],
                ) {
                    rpo_used = true;
                    let denom = 1.0 + total_eff as f32;
                    for (r, &(_, rep_act, rep_sub)) in legal_reps[..n_reps].iter().enumerate() {
                        let ei = matched[r] as usize;
                        let edge = &self.edges[ei];
                        let score = pi_star[r] * avail_arr[r] - (eff_arr[r] as f32) / denom;
                        if score > best_score {
                            best_score = score;
                            let chosen_act = if is_opp_node
                                && is_opp_tune_bucket(edge.key)
                                && (IDX_TUNE_BASE..IDX_DECLARE_END)
                                    .contains(&(edge.action_idx as usize))
                                && ((cur_bits >> edge.action_idx) & 1) != 0
                                && opp_tune_bucket_key(
                                    reg,
                                    &det_game.state,
                                    edge.action_idx as usize,
                                ) == edge.key
                            {
                                edge.action_idx as usize
                            } else {
                                rep_act as usize
                            };
                            best_edge = Some((ei, chosen_act, rep_sub));
                        }
                    }
                }
            }
            if !rpo_used {
                for (r, &(_, rep_act, rep_sub)) in legal_reps[..n_reps].iter().enumerate() {
                    let ei = matched[r] as usize;
                    let edge = &self.edges[ei];
                    let eff_visits = edge.visits + u32::from(edge.in_flight);
                    let q = if eff_visits > 0 {
                        (edge.value_sum - f32::from(edge.in_flight)) / (eff_visits as f32)
                    } else {
                        fpu
                    };
                    let norm_prior = if legal_prior_sum > 0.0 {
                        if edge.prior.is_finite() && edge.prior > 0.0 {
                            edge.prior / legal_prior_sum
                        } else {
                            0.0
                        }
                    } else {
                        1.0 / (n_reps.max(1) as f32)
                    };
                    // True SO-ISMCTS availability scaling (prevents rare unseen random cards
                    // from receiving full global `sqrt_n` exploration blowup).
                    let avail_scale = ((edge.avail_count.max(1) as f32).sqrt()).min(sqrt_n);
                    let u = c_puct * norm_prior * avail_scale / (1.0 + eff_visits as f32);
                    let score = q + u + if na_used { na_deltas[r] } else { 0.0 };
                    if score > best_score {
                        best_score = score;
                        // For collapsed opp tuning, play the highest-prior legal tuning action in the same bucket if still legal.
                        let chosen_act = if is_opp_node
                            && is_opp_tune_bucket(edge.key)
                            && (IDX_TUNE_BASE..IDX_DECLARE_END)
                                .contains(&(edge.action_idx as usize))
                            && ((cur_bits >> edge.action_idx) & 1) != 0
                            && opp_tune_bucket_key(reg, &det_game.state, edge.action_idx as usize)
                                == edge.key
                        {
                            edge.action_idx as usize
                        } else {
                            rep_act as usize
                        };
                        best_edge = Some((ei, chosen_act, rep_sub));
                    }
                }
            }

            let Some((chosen_edge, act_idx, chosen_sub)) = best_edge else {
                return Some((None, cur_actor, None, cur_bits));
            };

            path.push((cur, chosen_edge));
            let inner_pre_rng = det_game.state.rng;
            let inner_pre_ph =
                player_pile_hand_sig(&det_game.state.players[(root_actor & 1) as usize]);
            if let Some(act) =
                Action::from_index(act_idx, det_game.state.waiting.is_choose_active())
            {
                det_game.step_rl_sub(reg, act, chosen_sub);
            }
            cur_bits = advance_interior_forced_and_reroll(reg, det_game);
            let inner_step_stoch = det_game.state.rng != inner_pre_rng
                || player_pile_hand_sig(&det_game.state.players[(root_actor & 1) as usize])
                    != inner_pre_ph;

            if det_game.state.is_terminal() {
                let tv = terminal_val_for(&det_game.state, cur_actor);
                return Some((None, cur_actor, Some(tv), 0));
            }

            let next_actor = det_game.state.current_actor().unwrap_or(0);
            if mg_round_cutoff && root_round >= 1 && det_game.state.round > root_round {
                return Some((None, next_actor, None, cur_bits));
            }

            let okey = outcome_bucket_key(&det_game.state);
            let (child_idx, created) = if let Some(cs) = chance_slot {
                let rkey = if public_obs_merge && next_actor != root_actor {
                    let priv_h = opp_private_route_hash(
                        det_game,
                        next_actor,
                        cur_bits,
                        !resample_rng_per_wave,
                    );
                    let base_rkey =
                        u64::from(okey) | (u64::from(particle_id) << 16) | (u64::from(cs) << 32);
                    fnv1a_u64_mix(base_rkey, priv_h) & !(1u64 << 63)
                } else {
                    u64::from(okey) | (u64::from(particle_id) << 16) | (u64::from(cs) << 32)
                };
                self.get_or_insert_child(chosen_edge, rkey, next_actor, particle_id)
            } else if public_obs_merge && next_actor == root_actor {
                let mkey = obs_merge_key(reg, det_game, root_actor, cur_bits);
                let (node_idx, created) = self.get_or_merge_observer_child(
                    chosen_edge,
                    mkey,
                    okey,
                    next_actor,
                    particle_id,
                    path,
                );
                if !created {
                    stats.obs_dag_merges = stats.obs_dag_merges.saturating_add(1);
                }
                (node_idx, created)
            } else if public_obs_merge && next_actor != root_actor {
                let priv_h =
                    opp_private_route_hash(det_game, next_actor, cur_bits, !resample_rng_per_wave);
                // Keep bit 63 = 0 so opponent route keys stay strictly disjoint from DAG observer keys (bit 63 = 1).
                let base_rkey = u64::from(okey) | (u64::from(particle_id) << 16);
                let rkey = fnv1a_u64_mix(base_rkey, priv_h) & !(1u64 << 63);
                self.get_or_insert_child(chosen_edge, rkey, next_actor, particle_id)
            } else {
                let (rkey, child_pid) = child_route_key_stoch(
                    okey,
                    next_actor,
                    root_actor,
                    cur_pid,
                    particle_id,
                    !resample_rng_per_wave && inner_step_stoch,
                );
                self.get_or_insert_child(chosen_edge, rkey, next_actor, child_pid)
            };
            if created {
                return Some((Some(child_idx), next_actor, None, cur_bits));
            }
            cur = child_idx;
        }

        let actor = det_game.state.current_actor().unwrap_or(0);
        Some((None, actor, None, cur_bits))
    }

    fn apply_virtual_loss(&mut self, path: &[(usize, usize)]) {
        for &(_, abs_edge_idx) in path {
            self.edges[abs_edge_idx].in_flight =
                self.edges[abs_edge_idx].in_flight.saturating_add(1);
        }
    }

    fn revert_virtual_loss(&mut self, path: &[(usize, usize)]) {
        for &(_, abs_edge_idx) in path {
            self.edges[abs_edge_idx].in_flight =
                self.edges[abs_edge_idx].in_flight.saturating_sub(1);
        }
    }

    fn backup(&mut self, path: &[(usize, usize)], leaf_actor: u8, leaf_val: f32) {
        let mut val = if leaf_val.is_finite() {
            leaf_val.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let mut prev_actor = leaf_actor;
        for &(node_idx, abs_edge_idx) in path.iter().rev() {
            let node_actor = self.nodes[node_idx].actor;
            if node_actor != prev_actor {
                val = -val;
                prev_actor = node_actor;
            }
            let edge = &mut self.edges[abs_edge_idx];
            edge.visits += 1;
            edge.value_sum += val;
        }
    }
}

#[allow(dead_code)]
#[inline]
fn advance_forced_1_action(reg: &RegistryV2, game: &mut GameV2) -> u128 {
    for _ in 0..8 {
        if game.state.is_terminal() {
            return 0;
        }
        let bits = game.legal_action_bits(reg);
        if bits.count_ones() != 1 {
            return bits;
        }
        let only = bits.trailing_zeros() as usize;
        // Defensive guard (currently unreachable because `WaitingV2::Action` also lists `DeclareEnd`).
        if matches!(game.state.waiting, WaitingV2::Action { .. }) {
            let actor = game.state.current_actor().unwrap_or(0);
            let mut subs = [0u8; 4];
            if game.has_multi_rl_target_action(reg, actor)
                && game.legal_sub_targets_for_rl_action(reg, actor, only, &mut subs) > 1
            {
                return bits;
            }
        }
        if let Some(a) = Action::from_index(only, game.state.waiting.is_choose_active()) {
            game.step_rl(reg, a);
        } else {
            return bits;
        }
    }
    if game.state.is_terminal() {
        0
    } else {
        game.legal_action_bits(reg)
    }
}

/// Deterministic single-preset interior `RerollDice` resolver used ONLY during tree descent
/// (`depth >= 1`, never at root!). Prevents the `16 x 16 = 256` un-deduplicated interior reroll
/// explosion when `mg_round_cutoff == false` while keeping `RollPhase -> Action` intact.
fn pick_interior_reroll_action(reg: &RegistryV2, game: &GameV2, bits: u128) -> Option<usize> {
    let WaitingV2::RerollDice { who, .. } = game.state.waiting else {
        return None;
    };
    let p = &game.state.players[(who & 1) as usize];
    let obs_dice = p.dice;
    // Prefer preset 1 (keep active-char elem + Omni), then 3 (active + team), then 15 (alive standby),
    // scoring by retained Omni/aligned/active-element/pair count.
    let active_elem = p
        .characters
        .iter()
        .find(|c| c.uid == p.active_char_uid && c.alive)
        .map_or(0usize, |c| {
            tag_bit::element_from_tags(reg.characters[c.def_idx as usize].tags) as usize
        });
    let mut standby_mask = 0u8;
    for c in &p.characters {
        if c.alive && c.uid != p.active_char_uid {
            let e = tag_bit::element_from_tags(reg.characters[c.def_idx as usize].tags) as usize;
            if (1..=7).contains(&e) {
                standby_mask |= 1u8 << (e - 1);
            }
        }
    }
    let mut best_a: Option<usize> = None;
    let mut best_score = i32::MIN;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if !(IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS).contains(&a) {
            continue;
        }
        let preset = (a - IDX_REROLL_BASE) as u8;
        let keep_mask = reroll_preset_to_keep_mask_v2(reg, &game.state, who, preset);
        // `reroll_keep_mask_to_pool` returns dice TO BE REROLLED (and omits Omni); compute kept
        // dice directly from `obs_dice` and `keep_mask` (bit `e - 1` = keep element `e`).
        let omni = i32::from(obs_dice.count(DiceKind::OmniOrAligned));
        let act_cnt =
            if (1..=7).contains(&active_elem) && (keep_mask & (1u8 << (active_elem - 1))) != 0 {
                i32::from(obs_dice.count(DiceKind::from_u8(active_elem as u8)))
            } else {
                0
            };
        let keep_stby_single = act_cnt + omni >= 3 || active_elem == 0;
        let mut standby_pairs = 0i32;
        let mut standby_singles = 0i32;
        let mut off_pairs = 0i32;
        let mut off_singles = 0i32;
        for e in 1..=7usize {
            if e == active_elem || (keep_mask & (1u8 << (e - 1))) == 0 {
                continue;
            }
            let c = i32::from(obs_dice.count(DiceKind::from_u8(e as u8)));
            if (standby_mask & (1u8 << (e - 1))) != 0 {
                standby_pairs += c / 2;
                standby_singles += c % 2;
            } else {
                off_pairs += c / 2;
                off_singles += c % 2;
            }
        }
        // Favor Omni > active element > standby pairs; keep standby singletons conditionally when
        // active+omni >= 3 (or no active element) to support fast swap plays; reroll off-element
        // dice (including pairs).
        let stby_single_w = if keep_stby_single { 4 } else { -1 };
        let score =
            omni * 100 + act_cnt * 24 + standby_pairs * 16 + standby_singles * stby_single_w
                - off_pairs * 4
                - off_singles * 4;
        if score > best_score {
            best_score = score;
            best_a = Some(a);
        }
    }
    best_a
}

#[inline]
fn advance_interior_forced_and_reroll(reg: &RegistryV2, game: &mut GameV2) -> u128 {
    for _ in 0..12 {
        if game.state.is_terminal() {
            return 0;
        }
        let bits = game.legal_action_bits(reg);
        if bits.count_ones() == 1 {
            let only = bits.trailing_zeros() as usize;
            // Defensive guard (currently unreachable because `WaitingV2::Action` also lists `DeclareEnd`).
            if matches!(game.state.waiting, WaitingV2::Action { .. }) {
                let actor = game.state.current_actor().unwrap_or(0);
                let mut subs = [0u8; 4];
                if game.has_multi_rl_target_action(reg, actor)
                    && game.legal_sub_targets_for_rl_action(reg, actor, only, &mut subs) > 1
                {
                    return bits;
                }
            }
            if let Some(a) = Action::from_index(only, game.state.waiting.is_choose_active()) {
                game.step_rl(reg, a);
                continue;
            }
            return bits;
        }
        if matches!(game.state.waiting, WaitingV2::RerollDice { .. })
            && let Some(ra) = pick_interior_reroll_action(reg, game, bits)
            && let Some(a) = Action::from_index(ra, false)
        {
            game.step_rl(reg, a);
            continue;
        }
        return bits;
    }
    if game.state.is_terminal() {
        0
    } else {
        game.legal_action_bits(reg)
    }
}

#[inline]
fn terminal_val_for(state: &GameStateV2, actor: u8) -> f32 {
    if state.winner == actor {
        1.0
    } else if state.winner <= 1 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}

#[inline]
fn hash_public_obs(
    obs: &[f32; ACTOR_OBS_DIM],
    toks: &[i32; NUM_ENTITY_TOKENS],
    eqs: &[i32; CHAR_EQUIP_SLOTS],
    bits: u128,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, bits as u64);
    mix(&mut h, (bits >> 64) as u64);
    for &t in toks {
        mix(&mut h, t as u64);
    }
    for &e in eqs {
        mix(&mut h, e as u64);
    }
    for chunk in obs.as_chunks::<2>().0 {
        let w = (chunk[0].to_bits() as u64) | ((chunk[1].to_bits() as u64) << 32);
        mix(&mut h, w);
    }
    h
}

#[inline]
fn hash_mix_my_deck(mut h: u64, md: &[i32; MY_DECK_SLOTS]) -> u64 {
    for &id in md {
        h ^= (id as u32) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn hash_mix_priv(mut h: u64, priv_vec: &[f32]) -> u64 {
    for chunk in priv_vec.as_chunks::<2>().0 {
        let w = (chunk[0].to_bits() as u64) | ((chunk[1].to_bits() as u64) << 32);
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
const fn dice_kind_for_lane(lane: usize) -> DiceKind {
    match lane {
        1 => DiceKind::Cryo,
        2 => DiceKind::Hydro,
        3 => DiceKind::Pyro,
        4 => DiceKind::Electro,
        5 => DiceKind::Anemo,
        6 => DiceKind::Geo,
        7 => DiceKind::Dendro,
        _ => DiceKind::OmniOrAligned,
    }
}

/// Validate `min_known_dice` (indexed by `DicePoolV2` lane: `0 = Omni, 1..=7 = Cryo..=Dendro`)
/// against `total_dice`. Clears all pins if the claimed sum exceeds `total_dice` so the pool
/// never exceeds `total_dice` or enforces a contradictory hint.
#[inline]
fn resolve_pinned_dice(min_known_dice: [u8; 8], total_dice: u8) -> ([u8; 8], u8) {
    let sum: usize = min_known_dice.iter().map(|&c| usize::from(c)).sum();
    if sum == 0 || sum > usize::from(total_dice) {
        ([0u8; 8], 0)
    } else {
        (min_known_dice, sum as u8)
    }
}

struct OppCandidate {
    def_idx: DefIdx,
    is_legend: bool,
    threat_bucket: Option<u8>,
    prior_w: f32,
}

/// Rules-legal universal Bayesian opponent deck completion pool built strictly from public info.
/// Zero peeking at opponent's hidden `hands`, `pile`, or `initial_pile_defs`.
struct OppLegalCardPool {
    /// One entry per remaining legal copy slot (up to `card_max_copies(ed) - seen_count`).
    candidates: Vec<OppCandidate>,
    /// Compact per-card slots `(slot, threat_bucket)` for `OppDeckPosterior::sample_coherent_deck`.
    legal_slots: Vec<(crate::opp_card_prior::LegalCardSlot, Option<u8>)>,
    /// Precomputed `official_id -> index` in `legal_slots` (reused across all K particles).
    avail_idx: HashMap<u32, usize>,
    posterior: crate::opp_card_prior::OppDeckPosterior,
    seen_defs: Vec<(DefIdx, u8)>,
    unseen_budget: usize,
    legend_already_seen: bool,
    known_hand_slots: Vec<(usize, Vec<DefIdx>, bool, bool)>,
    min_known_dice: [u8; 8],
    legend_hint: OppLegendHint,
    opp_seen_n: u16,
    opp_hidden_rem: u16,
    opp_n_tmpls: u16,
    opp_fallback_used: bool,
    opp_pair_fallback_used: bool,
    opp_post_cands: u16,
}

impl OppLegalCardPool {
    #[cfg_attr(not(test), allow(dead_code))]
    fn build(
        reg: &RegistryV2,
        game: &GameV2,
        observer: u8,
        evidence: Option<&OppDeckEvidence>,
        opp_burst_tilt: f32,
    ) -> Self {
        Self::build_with_options(
            reg,
            game,
            observer,
            evidence,
            opp_burst_tilt,
            0.0,
            false,
            0.0,
            None,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_options(
        reg: &RegistryV2,
        game: &GameV2,
        observer: u8,
        evidence: Option<&OppDeckEvidence>,
        opp_burst_tilt: f32,
        opp_tech_floor: f32,
        weight_opp_templates: bool,
        mps_prior_weight: f32,
        mps_prior_path: Option<&str>,
        adaptive_mps: bool,
        forensic_lr: bool,
    ) -> Self {
        let opp = ((observer & 1) ^ 1) as usize;
        let p_opp = &game.state.players[opp];

        let mut team_char_ids = [0u32; 3];
        let mut elem_counts = [0u8; 8];
        let mut weapon_mask = 0u128;
        let mut team_tags = [0u128; 3];
        for (i, ch) in p_opp.characters.iter().enumerate() {
            // Prefer immutable starting character official ID (preserved across mid-game form
            // changes such as Furina/Skirk/Signora/Azhdaha) so deck-legality & template lookup
            // never collapse mid-match; fall back to runtime `ch.def_idx` only when unset (`0`).
            let init_oid = p_opp.initial_char_ids[i];
            let cdef_opt = if init_oid != 0 {
                reg.find_char(init_oid)
                    .and_then(|didx| reg.characters.get(usize::from(didx)))
            } else {
                None
            }
            .or_else(|| reg.characters.get(usize::from(ch.def_idx)));
            if let Some(cdef) = cdef_opt {
                team_char_ids[i] = cdef.official_id;
                team_tags[i] = cdef.tags;
                let elem = tag_bit::element_from_tags(cdef.tags) as usize;
                if (1..=7).contains(&elem) {
                    elem_counts[elem] = elem_counts[elem].saturating_add(1);
                }
                weapon_mask |= cdef.tags & tag_bit::WEAPON_MASK;
            }
        }

        let mut seen_counts: HashMap<u32, u8> = HashMap::new();
        let hidden_removed: usize;
        if let Some(ev) = evidence {
            for &(oid, cnt) in &ev.seen_initial_counts {
                if oid != 0 && cnt > 0 {
                    let e = seen_counts.entry(oid).or_insert(0);
                    *e = e.saturating_add(cnt);
                }
            }
            hidden_removed = ev.hidden_initial_removed as usize;
        } else {
            // Strictly public zones only (never touch `hands`, `pile`, or `initial_pile_defs`).
            let mut board_counts: HashMap<u32, u8> = HashMap::new();
            for ch in &p_opp.characters {
                for ent in ch.entities.as_slice() {
                    if let Some(ed) = reg.entities.get(usize::from(ent.def_idx))
                        && is_obtainable_action_card(ed)
                    {
                        let e = board_counts.entry(ed.official_id).or_insert(0);
                        *e = e.saturating_add(1);
                    }
                }
            }
            for sp in p_opp.supports.as_slice() {
                if let Some(ed) = reg.entities.get(usize::from(sp.def_idx))
                    && is_obtainable_action_card(ed)
                {
                    let e = board_counts.entry(ed.official_id).or_insert(0);
                    *e = e.saturating_add(1);
                }
            }
            for hc in p_opp.hands.as_slice() {
                if hc.is_revealed
                    && !hc.not_initial
                    && let Some(ed) = reg.entities.get(usize::from(hc.def_idx))
                    && is_obtainable_action_card(ed)
                {
                    let e = board_counts.entry(ed.official_id).or_insert(0);
                    *e = e.saturating_add(1);
                }
            }
            let mut tuned_hidden = 0usize;
            for h in game.history.as_slice() {
                if h.actor as usize != opp {
                    continue;
                }
                if h.kind == history_kind::ELEMENTAL_TUNING {
                    tuned_hidden += 1;
                } else if h.kind == history_kind::PLAY_CARD
                    && h.def_idx != INVALID_DEF
                    && let Some(ed) = reg.entities.get(usize::from(h.def_idx))
                    && is_obtainable_action_card(ed)
                {
                    // Avoid double-counting a card already visible on board or replayed via Lyresong.
                    board_counts.entry(ed.official_id).or_insert(1);
                }
            }
            seen_counts = board_counts;
            hidden_removed = tuned_hidden;
        }

        let min_known_dice = evidence.map_or([0u8; 8], |ev| ev.min_known_dice);
        let legend_hint = evidence.map_or(OppLegendHint::Unconstrained, |ev| ev.legend_hint);
        let mut seen_defs: Vec<(DefIdx, u8)> = Vec::with_capacity(seen_counts.len());
        let mut seen_oid_pairs: Vec<(u32, u8)> = Vec::with_capacity(seen_counts.len());
        let mut total_seen_initial = 0usize;
        let mut legend_already_seen = p_opp.legend_used || legend_hint == OppLegendHint::Impossible;
        for (&oid, cnt) in &mut seen_counts {
            if let Some(di) = reg.find_entity(oid) {
                let ed = &reg.entities[usize::from(di)];
                let max_c = card_max_copies(ed) as u8;
                let clamped = (*cnt).min(max_c);
                *cnt = clamped;
                if (ed.tags & tag_bit::LEGEND) != 0 && clamped > 0 {
                    legend_already_seen = true;
                }
                seen_defs.push((di, clamped));
                seen_oid_pairs.push((oid, clamped));
                total_seen_initial += usize::from(clamped);
            }
        }
        let unseen_budget =
            MAX_INITIAL_PILE.saturating_sub(total_seen_initial.saturating_add(hidden_removed));

        let team_prior = crate::opp_card_prior::TeamDeckPrior::lookup(team_char_ids);
        let mut posterior =
            crate::opp_card_prior::OppDeckPosterior::from_evidence_with_full_options(
                team_char_ids,
                &seen_oid_pairs,
                legend_already_seen,
                opp_burst_tilt,
                weight_opp_templates,
                forensic_lr,
            )
            .with_tech_floor(opp_tech_floor);
        let clamped_mps_w = if mps_prior_weight.is_finite() {
            mps_prior_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if clamped_mps_w > 0.0
            && let Some(cached_mps) = crate::mps_prior::load_cached_mps_prior(mps_prior_path)
        {
            if adaptive_mps {
                posterior.attach_mps_prior_adaptive(team_char_ids, &cached_mps, clamped_mps_w);
            } else {
                posterior.attach_mps_prior(team_char_ids, &cached_mps, clamped_mps_w);
            }
        }
        let opp_n_tmpls = posterior.n_exact_templates().max(team_prior.n_templates());
        let opp_fallback_used = team_prior.fallback_used();
        let opp_pair_fallback_used = posterior.used_pair_fallback();
        let opp_post_cands = posterior.n_candidates().min(u16::MAX as usize) as u16;
        let mut candidates = Vec::with_capacity(512);
        let mut legal_slots = Vec::with_capacity(320);
        for (di, ed) in reg.entities.iter().enumerate() {
            if !is_obtainable_action_card(ed) {
                continue;
            }
            let is_talent = talent_required_char_id(ed);
            if let Some(req_char) = is_talent
                && !team_char_ids.contains(&req_char)
            {
                continue;
            }
            let req_elem = card_required_element(ed.official_id);
            if let Some(re) = req_elem {
                let ei = re as usize;
                if !(1..=7).contains(&ei) || elem_counts[ei] < 2 {
                    continue;
                }
            }
            let req_tag = card_required_char_tag(ed.official_id);
            if let Some((rt, _)) = req_tag {
                let match_cnt = team_tags.iter().filter(|&&t| (t & rt) != 0).count();
                if match_cnt < 2 {
                    continue;
                }
            }
            if (ed.tags & tag_bit::WEAPON) != 0
                && (ed.tags & tag_bit::WEAPON_MASK & weapon_mask) == 0
            {
                continue;
            }
            let is_legend = (ed.tags & tag_bit::LEGEND) != 0;
            if is_legend && legend_already_seen {
                continue;
            }
            let max_c = card_max_copies(ed) as u8;
            let seen_c = seen_counts.get(&ed.official_id).copied().unwrap_or(0);
            let rem_c = max_c.saturating_sub(seen_c);
            if rem_c == 0 {
                continue;
            }
            let threat_bucket = threat_bucket_for_def(reg, di as u16).map(|b| b as u8);
            let prior_w = team_prior.card_prior(ed.official_id);
            legal_slots.push((
                crate::opp_card_prior::LegalCardSlot {
                    official_id: ed.official_id,
                    rem_copies: rem_c,
                    is_legend,
                    weight: prior_w,
                },
                threat_bucket,
            ));
            for _ in 0..rem_c {
                candidates.push(OppCandidate {
                    def_idx: di as DefIdx,
                    is_legend,
                    threat_bucket,
                    prior_w,
                });
            }
        }
        if posterior.mps_weight() > 0.0 && !legal_slots.is_empty() {
            let mut raw_slots: Vec<crate::opp_card_prior::LegalCardSlot> =
                legal_slots.iter().map(|&(s, _)| s).collect();
            posterior.blend_slot_weights(&mut raw_slots, legend_already_seen);
            let mut cand_cursor = 0usize;
            for ((slot, _), blended) in legal_slots.iter_mut().zip(raw_slots.iter()) {
                slot.weight = blended.weight;
                for _ in 0..slot.rem_copies {
                    if let Some(c) = candidates.get_mut(cand_cursor) {
                        c.prior_w = blended.weight;
                    }
                    cand_cursor += 1;
                }
            }
        }

        let mut known_hand_slots: Vec<(usize, Vec<DefIdx>, bool, bool)> = Vec::new();
        if let Some(ev) = evidence {
            for &(slot, ref ids, is_non_initial) in &ev.known_hand_slots {
                if slot >= MAX_HANDS {
                    continue;
                }
                let mut resolved: Vec<DefIdx> = Vec::with_capacity(ids.len());
                for &oid in ids {
                    if let Some(di) = reg.find_entity(oid) {
                        resolved.push(di);
                    }
                }
                if !resolved.is_empty() {
                    let is_rev = p_opp
                        .hands
                        .as_slice()
                        .get(slot)
                        .is_some_and(|hc| hc.is_revealed);
                    known_hand_slots.push((slot, resolved, is_non_initial, is_rev));
                }
            }
        }
        for (slot, hc) in p_opp.hands.as_slice().iter().enumerate() {
            if hc.is_revealed
                && slot < MAX_HANDS
                && !known_hand_slots.iter().any(|&(s, _, _, _)| s == slot)
            {
                known_hand_slots.push((slot, vec![hc.def_idx], hc.not_initial, true));
            }
        }

        let mut avail_idx: HashMap<u32, usize> = HashMap::with_capacity(legal_slots.len());
        for (i, &(slot, _)) in legal_slots.iter().enumerate() {
            avail_idx.entry(slot.official_id).or_insert(i);
        }

        Self {
            candidates,
            legal_slots,
            avail_idx,
            posterior,
            seen_defs,
            unseen_budget,
            legend_already_seen,
            known_hand_slots,
            min_known_dice,
            legend_hint,
            opp_seen_n: total_seen_initial.min(u16::MAX as usize) as u16,
            opp_hidden_rem: hidden_removed.min(u16::MAX as usize) as u16,
            opp_n_tmpls,
            opp_fallback_used,
            opp_pair_fallback_used,
            opp_post_cands,
        }
    }
}

/// Belief-sampled opponent dice + rules-legal universal Bayesian determinization (zero hidden-info peeking when `blind_opp_deck`).
#[cfg(test)]
fn sample_belief_determinization(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    rng: &mut MinStdRng,
) -> GameV2 {
    let pool = OppLegalCardPool::build(reg, game, observer, None, 0.0);
    sample_belief_determinization_with_pool(
        reg,
        game,
        observer,
        root_belief,
        Some(&pool),
        true,
        rng,
    )
}

fn precompute_weighted_slots(
    pool: &OppLegalCardPool,
    root_belief: &[f32; PRIVILEGED_DIM],
    belief_hand_order: bool,
) -> (Vec<crate::opp_card_prior::LegalCardSlot>, Option<Vec<f32>>) {
    let mut bucket_w = [1.0f32; NUM_THREAT_BUCKETS];
    let mut hand_bucket_w = [1.0f32; NUM_THREAT_BUCKETS];
    for bi in 0..NUM_THREAT_BUCKETS {
        let raw = root_belief[32 + bi];
        let sig = if raw.is_finite() { sigmoid(raw) } else { 0.5 };
        bucket_w[bi] = 0.25 + 2.5 * sig;
        if belief_hand_order {
            // Tempered <=3.0x ratio decoupled from deck `prior_w` to prevent particle collapse.
            hand_bucket_w[bi] = 0.5 + 1.0 * sig;
        }
    }
    let weighted_slots: Vec<crate::opp_card_prior::LegalCardSlot> = pool
        .legal_slots
        .iter()
        .map(|&(mut slot, tb)| {
            let base_w = tb.map_or(1.0, |bi| bucket_w[usize::from(bi)]);
            slot.weight = (base_w * slot.weight).max(1e-4);
            slot
        })
        .collect();
    let hand_bw = belief_hand_order.then(|| {
        pool.legal_slots
            .iter()
            .map(|&(_, tb)| tb.map_or(1.0, |bi| hand_bucket_w[usize::from(bi)]))
            .collect()
    });
    (weighted_slots, hand_bw)
}

#[cfg(test)]
fn sample_belief_determinization_with_pool(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    pool_opt: Option<&OppLegalCardPool>,
    blind_opp_deck: bool,
    rng: &mut MinStdRng,
) -> GameV2 {
    let prepped = pool_opt.map(|pool| precompute_weighted_slots(pool, root_belief, false));
    let prepped_ref = prepped
        .as_ref()
        .map(|(ws, hbw)| (ws.as_slice(), hbw.as_deref()));
    sample_belief_determinization_with_prepped(
        reg,
        game,
        observer,
        root_belief,
        pool_opt,
        prepped_ref,
        blind_opp_deck,
        None,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_belief_determinization_with_prepped(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    pool_opt: Option<&OppLegalCardPool>,
    prepped_opt: Option<(&[crate::opp_card_prior::LegalCardSlot], Option<&[f32]>)>,
    blind_opp_deck: bool,
    stratified_u: Option<(f32, f32)>,
    rng: &mut MinStdRng,
) -> GameV2 {
    let mut det = *game;
    let me = (observer & 1) as usize;
    let opp = me ^ 1;
    // Always reseed RNG per determinization so rerolls, future rolls, and random draws vary across worlds.
    det.state.rng = RngV2::new_exact(rng.next_u32().max(1));

    // P0-1: unconditionally scrub Seat 0's secret opening lead from `ContFrame::InitActives`
    // under `blind_opp_deck`, even when `init_actives_marginalize` is disabled (`--legacy-search`).
    if blind_opp_deck
        && matches!(
            det.state.waiting,
            WaitingV2::ChooseActive { who, is_init: true } if who == (observer & 1)
        )
        && matches!(
            det.stack.top_frame(),
            Some(retaim_core::v2::events::ContFrame::InitActives { chosen, .. })
                if chosen[opp] != 255
        )
    {
        let mut alive_slots = [0u8; 3];
        let mut n_alive = 0usize;
        for (s, ch) in det.state.players[opp].characters.iter().enumerate() {
            if ch.alive {
                alive_slots[n_alive] = s as u8;
                n_alive += 1;
            }
        }
        let pick = if n_alive > 0 {
            alive_slots[(rng.next_u32() as usize) % n_alive]
        } else {
            0
        };
        let mut new_chosen = [255u8; 2];
        new_chosen[opp] = pick;
        let _ = det.stack.pop_frame();
        let _ = det
            .stack
            .push_frame(retaim_core::v2::events::ContFrame::InitActives {
                chosen: new_chosen,
                next_who: observer & 1,
            });
    }

    // 1. Sample opponent dice from Belief Head `[0..8]` (trained against `count * 0.25`) while conserving total dice count.
    //    Under ST-IBI (`blind_opp_deck`), pin `min_known_dice` FIRST (cleared safely if sum > total_dice)
    //    and sample only the remaining `total_dice - pinned_total` dice.
    let mut total_dice = det.state.players[opp].dice.total();
    if det.state.phase == PhaseKind::Roll
        && matches!(det.state.waiting, WaitingV2::RerollDice { .. })
    {
        total_dice = det.state.config.roll_dice_count.clamp(1, 16);
    }
    let (pinned_counts, pinned_total) = if blind_opp_deck && let Some(pool) = pool_opt {
        resolve_pinned_dice(pool.min_known_dice, total_dice)
    } else {
        ([0u8; 8], 0)
    };
    let rem_dice = total_dice.saturating_sub(pinned_total);
    let mut new_dice = DicePoolV2::EMPTY;
    for (lane, &cnt) in pinned_counts.iter().enumerate() {
        if cnt > 0 {
            new_dice.add(dice_kind_for_lane(lane), cnt);
        }
    }
    if rem_dice == 0 && pinned_total > 0 {
        det.state.players[opp].dice = new_dice;
    } else if total_dice >= 4 {
        // Multimodal post-reroll opponent dice sampler: preserves active-keep AND
        // standby-keep (31.2% R1, 40.7% rainbow) + rainbow R2+ Omni concentration.
        let p_opp = &det.state.players[opp];
        let active_slot = p_opp.active_slot().unwrap_or(0).min(2);
        let active_elem = p_opp
            .characters
            .get(active_slot)
            .filter(|ch| ch.alive)
            .and_then(|ch| reg.characters.get(usize::from(ch.def_idx)))
            .map(|cdef| tag_bit::element_from_tags(cdef.tags) as usize)
            .filter(|e| (1..=7).contains(e))
            .unwrap_or(0);
        let mut distinct_elems = [0usize; 3];
        let mut n_distinct = 0usize;
        let mut standby_elems = [0usize; 2];
        let mut n_standby = 0usize;
        for (slot, ch) in p_opp.characters.iter().enumerate() {
            if !ch.alive {
                continue;
            }
            if let Some(cdef) = reg.characters.get(usize::from(ch.def_idx)) {
                let elem = tag_bit::element_from_tags(cdef.tags) as usize;
                if (1..=7).contains(&elem) {
                    if !distinct_elems[..n_distinct].contains(&elem) && n_distinct < 3 {
                        distinct_elems[n_distinct] = elem;
                        n_distinct += 1;
                    }
                    if slot != active_slot
                        && elem != active_elem
                        && !standby_elems[..n_standby].contains(&elem)
                        && n_standby < 2
                    {
                        standby_elems[n_standby] = elem;
                        n_standby += 1;
                    }
                }
            }
        }
        if n_distinct > 0 {
            let mut mode_elems = [0usize; 3];
            let mut mode_w = [0.0f32; 3];
            let mut n_modes = 0usize;
            if active_elem > 0 {
                let bw = if root_belief[active_elem - 1].is_finite() {
                    root_belief[active_elem - 1].clamp(0.0, 4.0)
                } else {
                    0.0
                };
                mode_elems[n_modes] = active_elem;
                mode_w[n_modes] = bw + 0.65;
                n_modes += 1;
            }
            let stby_bonus = if n_standby > 0 {
                0.35 / (n_standby as f32)
            } else {
                0.0
            };
            for &se in &standby_elems[..n_standby] {
                let bw = if root_belief[se - 1].is_finite() {
                    root_belief[se - 1].clamp(0.0, 4.0)
                } else {
                    0.0
                };
                mode_elems[n_modes] = se;
                mode_w[n_modes] = bw + stby_bonus;
                n_modes += 1;
            }
            let m_sum: f32 = mode_w[..n_modes].iter().sum();
            let mut pick_u = ((rng.next_u32() as f32) / 2_147_483_647.0) * m_sum;
            let mut target_elem = mode_elems[0];
            for mi in 0..n_modes {
                if pick_u <= mode_w[mi] {
                    target_elem = mode_elems[mi];
                    break;
                }
                pick_u -= mode_w[mi];
            }
            let omni_elevated =
                n_distinct == 3 && root_belief[7].is_finite() && root_belief[7] > 0.35;
            let omni_reroll_w = if omni_elevated { 1.35f32 } else { 1.0f32 };
            let reroll_sum = 7.0 + omni_reroll_w;
            for _ in 0..rem_dice {
                let mut roll = rng.next_bound(8); // 0 = Omni, 1..=7 = elem
                if roll != 0 && roll != target_elem {
                    let ru = ((rng.next_u32() as f32) / 2_147_483_647.0) * reroll_sum;
                    roll = if ru < omni_reroll_w {
                        0
                    } else {
                        1 + rng.next_bound(7)
                    };
                }
                let dk = if roll == 0 {
                    DiceKind::OmniOrAligned
                } else {
                    DiceKind::from_u8(roll as u8)
                };
                new_dice.add(dk, 1);
            }
            det.state.players[opp].dice = new_dice;
        } else {
            for _ in 0..rem_dice {
                let roll = rng.next_bound(8);
                let dk = if roll == 0 {
                    DiceKind::OmniOrAligned
                } else {
                    DiceKind::from_u8(roll as u8)
                };
                new_dice.add(dk, 1);
            }
            det.state.players[opp].dice = new_dice;
        }
    } else if rem_dice > 0 {
        let mut weights = [0.0f32; 8];
        let mut w_sum = 0.0f32;
        for (i, (dst, &raw)) in weights.iter_mut().zip(root_belief[..8].iter()).enumerate() {
            let pinned_lane = if i == 7 { 0 } else { i + 1 };
            let w = if raw.is_finite() {
                let residual =
                    (raw.clamp(0.0, 4.0) * 4.0 - f32::from(pinned_counts[pinned_lane])).max(0.0);
                residual + 0.005 * f32::from(rem_dice)
            } else {
                0.125
            };
            *dst = w;
            w_sum += w;
        }
        for _ in 0..rem_dice {
            let mut u = ((rng.next_u32() as f32) / 2_147_483_647.0) * w_sum;
            let mut chosen = 7usize;
            for (i, &w) in weights.iter().enumerate() {
                if u <= w {
                    chosen = i;
                    break;
                }
                u -= w;
            }
            let dk = if chosen == 7 {
                DiceKind::OmniOrAligned
            } else {
                DiceKind::from_u8((chosen + 1) as u8)
            };
            new_dice.add(dk, 1);
        }
        det.state.players[opp].dice = new_dice;
    }

    // 2. Opponent hand/pile determinization.
    let hand_len = det.state.players[opp].hands.len();
    let pile_len = det.state.players[opp].pile.len();
    let total = hand_len + pile_len;
    let fallback_card = reg.find_entity(332004).unwrap_or(0);

    if blind_opp_deck && let Some(pool) = pool_opt {
        // NEVER read `c.def_idx` of hidden opponent cards or secret `initial_pile_defs`.
        // Overwrite ALL opponent hand + pile slots in-place while preserving `uid` so any
        // `AttachmentInst.host_uid` stays valid without pinning `fallback_card` or leaking IDs.
        let p_opp = &mut det.state.players[opp];
        let mut pinned_slot: [Option<usize>; MAX_HANDS] = [None; MAX_HANDS];
        let mut pinned_count = 0usize;
        for (pi, &(slot, _, _, _)) in pool.known_hand_slots.iter().enumerate() {
            if slot < hand_len && pinned_slot[slot].is_none() {
                pinned_slot[slot] = Some(pi);
                pinned_count += 1;
            }
        }
        let unpinned_slots = (hand_len - pinned_count) + pile_len;
        let is_legend_def = |didx: DefIdx| -> bool {
            reg.entities
                .get(usize::from(didx))
                .is_some_and(|ed| (ed.tags & tag_bit::LEGEND) != 0)
        };
        let (forbid_unpinned_legend, only_legend_slot) = match pool.legend_hint {
            OppLegendHint::Unconstrained => (pool.legend_already_seen, None),
            OppLegendHint::Impossible => (true, None),
            OppLegendHint::OnlyHandSlot(slot) => {
                if slot < hand_len && pinned_slot[slot].is_none() && !pool.legend_already_seen {
                    (false, Some(slot))
                } else {
                    // Out-of-bounds, already pinned, or legend already seen/used:
                    // never overwrite a pinned slot; forbid Legends across all unpinned slots.
                    (true, None)
                }
            }
        };
        let mut target_legend_k: Option<usize> = None;
        if let Some(target_slot) = only_legend_slot {
            let mut k_idx = 0usize;
            for (s, pin) in pinned_slot.iter().enumerate().take(hand_len) {
                if pin.is_none() {
                    if s == target_slot {
                        target_legend_k = Some(k_idx);
                        break;
                    }
                    k_idx += 1;
                }
            }
        }

        let mut sampled: Vec<(DefIdx, bool)> = Vec::with_capacity(unpinned_slots);
        let initial_cap = unpinned_slots.min(pool.unseen_budget);
        if initial_cap > 0 && !pool.legal_slots.is_empty() {
            let owned_fallback;
            let (weighted_slots, hand_bw) = match prepped_opt {
                Some(pair) => pair,
                None => {
                    owned_fallback = precompute_weighted_slots(pool, root_belief, false);
                    (owned_fallback.0.as_slice(), owned_fallback.1.as_deref())
                }
            };
            let coherent_oids = pool.posterior.sample_coherent_deck_with_belief_stratified(
                initial_cap,
                weighted_slots,
                &pool.avail_idx,
                hand_bw,
                forbid_unpinned_legend || pool.legend_already_seen,
                stratified_u,
                rng,
            );
            for oid in coherent_oids {
                if let Some(di) = reg.find_entity(oid) {
                    sampled.push((di, false));
                }
            }
        }
        // If opponent holds extra generated cards beyond remaining initial-deck budget,
        // fill remaining slots with non-legend legal cards without violating legend <= 1.
        if sampled.len() < unpinned_slots && !pool.candidates.is_empty() {
            let mut bucket_w = [1.0f32; NUM_THREAT_BUCKETS];
            for (bi, dst) in bucket_w.iter_mut().enumerate() {
                let raw = root_belief[32 + bi];
                let sig = if raw.is_finite() { sigmoid(raw) } else { 0.5 };
                *dst = 0.25 + 2.5 * sig;
            }
            let need = unpinned_slots - sampled.len();
            let mut keyed: Vec<(f32, usize)> = Vec::with_capacity(pool.candidates.len());
            for (ci, cand) in pool.candidates.iter().enumerate() {
                if cand.is_legend {
                    continue;
                }
                let base_w = cand
                    .threat_bucket
                    .map_or(1.0, |bi| bucket_w[usize::from(bi)]);
                let w = (base_w * cand.prior_w).max(1e-4);
                let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                keyed.push((-u.ln() / w, ci));
            }
            let take_k = need.min(keyed.len());
            if take_k > 0 && take_k < keyed.len() {
                keyed.select_nth_unstable_by(take_k - 1, |a, b| a.0.total_cmp(&b.0));
            }
            keyed[..take_k].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, ci) in &keyed[..take_k] {
                sampled.push((pool.candidates[ci].def_idx, true));
            }
        }
        while sampled.len() < unpinned_slots {
            sampled.push((fallback_card, true));
        }

        // Enforce ST-IBI `OppLegendHint` on unpinned slots without duplicating or overwriting pinned slots.
        let non_leg_fallback = pool
            .candidates
            .iter()
            .find(|c| !c.is_legend)
            .map_or(fallback_card, |c| c.def_idx);
        if let Some(target_k) = target_legend_k {
            if let Some(leg_pos) = sampled.iter().position(|&(d, _)| is_legend_def(d))
                && leg_pos != target_k
                && target_k < sampled.len()
            {
                sampled.swap(leg_pos, target_k);
            }
            for (si, item) in sampled.iter_mut().enumerate() {
                if si != target_k && is_legend_def(item.0) {
                    item.0 = non_leg_fallback;
                    item.1 = true;
                }
            }
        } else if forbid_unpinned_legend {
            for item in &mut sampled {
                if is_legend_def(item.0) {
                    item.0 = non_leg_fallback;
                    item.1 = true;
                }
            }
        }

        let unpinned_hand_slots = hand_len.saturating_sub(pinned_count);
        if unpinned_hand_slots < sampled.len() {
            rng.shuffle(&mut sampled[unpinned_hand_slots..]);
        }

        let mut seen_budget_left: Vec<(DefIdx, u8)> = pool.seen_defs.clone();
        let mut extra_pinned_initial: Vec<DefIdx> = Vec::new();
        let mut k = 0usize;
        for (slot, hc) in p_opp.hands.as_mut_slice().iter_mut().enumerate() {
            let (didx, is_extra, is_rev) = if let Some(pi) = pinned_slot[slot] {
                let (_, ref cands, is_non_initial, is_revealed_pin) = pool.known_hand_slots[pi];
                let d = cands[rng.next_bound(cands.len())];
                if !is_non_initial {
                    if let Some((_, rem)) = seen_budget_left.iter_mut().find(|(sd, _)| *sd == d)
                        && *rem > 0
                    {
                        *rem -= 1;
                    } else {
                        extra_pinned_initial.push(d);
                    }
                }
                (d, is_non_initial, is_revealed_pin)
            } else {
                let (d, ex) = sampled[k];
                k += 1;
                (d, ex, false)
            };
            hc.def_idx = didx;
            hc.not_initial = is_extra;
            hc.is_revealed = is_rev;
            hc.uninit_vars = false;
            hc.vars = retaim_core::v2::primitives::compute_inserted_vars(
                reg.entities[usize::from(didx)].var_configs,
                None,
                &[],
                false,
            );
        }
        for pc in p_opp.pile.as_mut_slice().iter_mut() {
            let (didx, is_extra) = sampled[k];
            pc.def_idx = didx;
            pc.not_initial = is_extra;
            pc.is_revealed = false;
            pc.uninit_vars = false;
            pc.vars = retaim_core::v2::primitives::compute_inserted_vars(
                reg.entities[usize::from(didx)].var_configs,
                None,
                &[],
                false,
            );
            k += 1;
        }

        // Replace opponent `initial_pile_defs` strictly with seen + pinned initial hand + sampled initial cards (zero leak!).
        p_opp.initial_pile_defs.clear();
        let mut init_counts: Vec<(DefIdx, u8)> = Vec::new();
        let mut init_has_legend = false;
        let seen_iter = pool
            .seen_defs
            .iter()
            .flat_map(|&(didx, cnt)| std::iter::repeat_n(didx, usize::from(cnt)));
        let sampled_iter = sampled
            .iter()
            .filter_map(|&(didx, is_extra)| (!is_extra).then_some(didx));
        for didx in seen_iter.chain(extra_pinned_initial).chain(sampled_iter) {
            if p_opp.initial_pile_defs.len() >= MAX_INITIAL_PILE {
                break;
            }
            let Some(ed) = reg.entities.get(usize::from(didx)) else {
                continue;
            };
            let is_leg = (ed.tags & tag_bit::LEGEND) != 0;
            if is_leg && init_has_legend {
                continue;
            }
            let max_c = card_max_copies(ed) as u8;
            if let Some((_, c)) = init_counts.iter_mut().find(|(sd, _)| *sd == didx) {
                if *c >= max_c {
                    continue;
                }
                *c = c.saturating_add(1);
            } else if max_c > 0 {
                init_counts.push((didx, 1));
            } else {
                continue;
            }
            if is_leg {
                init_has_legend = true;
            }
            p_opp.initial_pile_defs.push(didx);
        }
        p_opp.listen_dirty = true;
    } else if hand_len > 0 && pile_len > 0 && total <= MAX_HANDS + MAX_PILE {
        // Non-blind oracle/ablation shuffle mode: preserve attached cards in their zone.
        let p_opp = &mut det.state.players[opp];
        let mut hand_attached = [false; MAX_HANDS];
        let mut pile_attached = [false; MAX_PILE];
        let mut keyed = [(0.0f32, CardInst::default()); MAX_HANDS + MAX_PILE];
        let mut idx = 0usize;
        for (i, &hc) in p_opp.hands.as_slice().iter().enumerate() {
            let has_att = p_opp.attachments.iter().any(|a| a.host_uid == hc.uid);
            let pinned = has_att || hc.is_revealed;
            hand_attached[i] = pinned;
            if !pinned {
                let w = threat_bucket_for_def(reg, hc.def_idx)
                    .map_or(1.0, |bi| 1.0 + 3.0 * sigmoid(root_belief[32 + bi]));
                let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                keyed[idx] = (-u.ln() / w, hc);
                idx += 1;
            }
        }
        for (i, &pc) in p_opp.pile.as_slice().iter().enumerate() {
            let has_att = p_opp.attachments.iter().any(|a| a.host_uid == pc.uid);
            pile_attached[i] = has_att;
            if !has_att {
                let w = threat_bucket_for_def(reg, pc.def_idx)
                    .map_or(1.0, |bi| 1.0 + 3.0 * sigmoid(root_belief[32 + bi]));
                let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                keyed[idx] = (-u.ln() / w, pc);
                idx += 1;
            }
        }
        keyed[..idx].sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut cursor = 0usize;
        for (i, slot) in p_opp.hands.as_mut_slice().iter_mut().enumerate() {
            if !hand_attached[i] {
                *slot = keyed[cursor].1;
                cursor += 1;
            }
        }
        for (i, slot) in p_opp.pile.as_mut_slice().iter_mut().enumerate() {
            if !pile_attached[i] {
                *slot = keyed[cursor].1;
                cursor += 1;
            }
        }
        p_opp.listen_dirty = true;
    } else {
        det.determinize_for_observer(observer, rng);
        det.state.rng = RngV2::new_exact(rng.next_u32().max(1));
        return det;
    }

    // 3. Always shuffle observer's own draw pile (pinning any attached own-pile cards) to prevent peeking / fixed TOML order.
    shuffle_own_pile(&mut det, observer, rng);
    det
}

#[inline]
fn shuffle_own_pile(det: &mut GameV2, observer: u8, rng: &mut MinStdRng) {
    let me = (observer & 1) as usize;
    let my_p = &mut det.state.players[me];
    let my_pile_len = my_p.pile.len();
    if my_pile_len > 1 {
        let mut unatt = [0usize; MAX_PILE];
        let mut n_unatt = 0usize;
        for (i, c) in my_p.pile.as_slice().iter().enumerate() {
            if !my_p.attachments.iter().any(|a| a.host_uid == c.uid) {
                unatt[n_unatt] = i;
                n_unatt += 1;
            }
        }
        for i in (1..n_unatt).rev() {
            let j = rng.next_bound(i + 1);
            my_p.pile.as_mut_slice().swap(unatt[i], unatt[j]);
        }
    }
}

/// Mild linear tail penalty beyond `root_rel_lp < threshold` on Action roots (e.g. `prior ≈ 6e-22`
/// 6-dice `DeclareEnd`), always measured against the pre-halving `root_max_lp` so eliminating the
/// top-prior move never weakens the penalty on extreme-OOD survivors.
#[inline]
fn ood_tail_penalty(root_rel_lp: f32, stochastic_root: bool, threshold: f32) -> f32 {
    if !stochastic_root && root_rel_lp < threshold {
        ((root_rel_lp - threshold) * 0.005).clamp(-0.20, 0.0)
    } else {
        0.0
    }
}

/// Compute how many top-prior candidates survive Action-root nucleus pruning.
/// Keeps top-k covering 99% cumulative probability or `p >= 0.005`, clamped to
/// `[root_min_keep.max(2), max_considered_actions.max(2)]`.
#[cfg(test)]
fn action_root_nucleus_keep(
    candidates: &[(usize, usize)],
    root_lp: &[f32; ACTION_SPACE_SIZE],
    max_considered_actions: usize,
    root_min_keep: usize,
) -> usize {
    let max_m = max_considered_actions.max(2).min(candidates.len());
    let max_lp = candidates
        .iter()
        .map(|&(a, _)| root_lp[a])
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = candidates
        .iter()
        .filter(|&&(a, _)| root_lp[a].is_finite() && max_lp.is_finite())
        .map(|&(a, _)| (root_lp[a] - max_lp).exp())
        .sum();
    let mut cum_prob = 0.0f32;
    let mut keep = 0usize;
    let min_keep = root_min_keep.max(2).min(max_m);
    for &(a, _) in candidates {
        if keep >= max_m {
            break;
        }
        let prob =
            if sum_exp.is_finite() && sum_exp > 0.0 && root_lp[a].is_finite() && max_lp.is_finite()
            {
                (root_lp[a] - max_lp).exp() / sum_exp
            } else {
                0.0
            };
        if keep < min_keep || prob >= 0.005 || cum_prob < 0.99 {
            keep += 1;
            cum_prob += prob;
        } else {
            break;
        }
    }
    keep.max(min_keep.min(candidates.len()))
}

/// Sibling-aware Action-root nucleus pruning: sums softmax probabilities across split
/// `base_group_key()` siblings before evaluating the `0.005` floor so splitting a card
/// by `run_occ` or `sub_target` never drops it below the pruning threshold.
#[cfg(test)]
fn action_root_nucleus_keep_grouped(
    candidates: &mut Vec<(usize, usize)>,
    root_lp: &[f32; ACTION_SPACE_SIZE],
    tree: &SoTree,
    max_considered_actions: usize,
    root_min_keep: usize,
) {
    let mut edge_lp = vec![f32::NEG_INFINITY; tree.edges.len()];
    for &(a, ei) in candidates.iter() {
        edge_lp[ei] = root_lp[a];
    }
    action_root_nucleus_keep_grouped_edge(
        candidates,
        &edge_lp,
        tree,
        max_considered_actions,
        root_min_keep,
    );
}

fn action_root_nucleus_keep_grouped_edge(
    candidates: &mut Vec<(usize, usize)>,
    edge_root_lp: &[f32],
    tree: &SoTree,
    max_considered_actions: usize,
    root_min_keep: usize,
) {
    let n = candidates.len();
    let max_m = max_considered_actions.max(2).min(n);
    let min_keep = root_min_keep.max(2).min(max_m);
    let max_lp = candidates
        .iter()
        .map(|&(_, ei)| edge_root_lp[ei])
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = candidates
        .iter()
        .filter(|&&(_, ei)| edge_root_lp[ei].is_finite() && max_lp.is_finite())
        .map(|&(_, ei)| (edge_root_lp[ei] - max_lp).exp())
        .sum();
    let probs: Vec<f32> = candidates
        .iter()
        .map(|&(_, ei)| {
            if sum_exp.is_finite()
                && sum_exp > 0.0
                && edge_root_lp[ei].is_finite()
                && max_lp.is_finite()
            {
                (edge_root_lp[ei] - max_lp).exp() / sum_exp
            } else {
                0.0
            }
        })
        .collect();
    let mut group_probs: HashMap<u64, f32> = HashMap::with_capacity(n);
    for (i, &(_, ei)) in candidates.iter().enumerate() {
        *group_probs
            .entry(tree.edges[ei].key.base_group_key())
            .or_insert(0.0) += probs[i];
    }
    let mut kept: Vec<(usize, usize)> = Vec::with_capacity(max_m);
    let mut cum_prob = 0.0f32;
    for (i, &(a, ei)) in candidates.iter().enumerate() {
        if kept.len() >= max_m {
            break;
        }
        let gp = group_probs
            .get(&tree.edges[ei].key.base_group_key())
            .copied()
            .unwrap_or(probs[i]);
        if kept.len() < min_keep || gp >= 0.005 || cum_prob < 0.99 {
            kept.push((a, ei));
            cum_prob += probs[i];
        }
    }
    *candidates = kept;
}

/// Allow early stop when top-2 share the same `run_occ_group_key()` with nearly identical Q
/// (`|q0 - q1| < 0.01`), neither is `def_penalized`, all non-siblings lag by `> req_gap`
/// with `>= req_visits` (128 / 0.25 if `top_prior_action` is in group, else 256 / 0.40),
/// and paired-CRN variance against the best non-sibling is not high (`<= 0.28`).
#[allow(clippy::too_many_arguments)]
fn sibling_tie_early_stop_ei(
    candidates: &[(usize, usize)],
    tree: &SoTree,
    def_penalized_edges: &[bool],
    top_prior_ei: Option<usize>,
    best_ei: usize,
    second_ei: usize,
    best_q: f32,
    second_q: f32,
    best_v: u32,
    second_v: u32,
    non_sib_paired_q_std: Option<f32>,
    _adaptive_budget: bool,
) -> bool {
    if best_ei == second_ei || !best_q.is_finite() || !second_q.is_finite() {
        return false;
    }
    if def_penalized_edges.get(best_ei).copied().unwrap_or(false)
        || def_penalized_edges.get(second_ei).copied().unwrap_or(false)
    {
        return false;
    }
    let gk = tree.edges[best_ei].key.run_occ_group_key();
    if gk != tree.edges[second_ei].key.run_occ_group_key() || (best_q - second_q).abs() >= 0.01 {
        return false;
    }
    if non_sib_paired_q_std.is_some_and(|s| !s.is_finite() || s > 0.28) {
        return false;
    }
    let top_prior_in_group = top_prior_ei.is_some_and(|tpi| {
        candidates
            .iter()
            .any(|&(_, ei)| ei == tpi && tree.edges[ei].key.run_occ_group_key() == gk)
    });
    let (req_visits, req_gap) = if top_prior_in_group {
        (128u32, 0.25f32)
    } else {
        (256u32, 0.40f32)
    };
    if best_v < req_visits || second_v < req_visits {
        return false;
    }
    for &(_, ei) in candidates {
        if tree.edges[ei].key.run_occ_group_key() == gk {
            continue;
        }
        let e = &tree.edges[ei];
        if e.visits < req_visits {
            return false;
        }
        let q = e.value_sum / (e.visits as f32);
        if !q.is_finite() || best_q - q <= req_gap {
            return false;
        }
    }
    true
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn sibling_tie_early_stop(
    candidates: &[(usize, usize)],
    tree: &SoTree,
    def_penalized_edges: &[bool],
    top_prior_action: usize,
    best_ei: usize,
    second_ei: usize,
    best_q: f32,
    second_q: f32,
    best_v: u32,
    second_v: u32,
    non_sib_paired_q_std: Option<f32>,
    adaptive_budget: bool,
) -> bool {
    let top_prior_ei = candidates
        .iter()
        .find(|&&(a, _)| a == top_prior_action)
        .map(|&(_, ei)| ei);
    sibling_tie_early_stop_ei(
        candidates,
        tree,
        def_penalized_edges,
        top_prior_ei,
        best_ei,
        second_ei,
        best_q,
        second_q,
        best_v,
        second_v,
        non_sib_paired_q_std,
        adaptive_budget,
    )
}

/// Compute the paired-CRN standard deviation of `Q(best, k) - Q(second, k)` across particles `k`
/// visited by BOTH root edges. Unlike pooled leaf variance, this measures true inter-world
/// disagreement on WHICH move is stronger and is never inflated by a large `Q(best) - Q(second)` gap.
/// Exact O(A log A) multiplicative chi^2 water-filling solver (zero heap alloc, `A <= 122`):
/// solves `pi*_i = p_i * max(0, 1 + (q_i - tau) / lambda)` subject to `sum_i pi*_i = 1`.
/// Returns `false` if inputs are degenerate (zero prior mass or non-finite values).
pub(crate) fn solve_chi2_rpo_policy(q: &[f32], p: &[f32], lambda: f32, out: &mut [f32]) -> bool {
    let n = q.len();
    if n == 0 || p.len() != n || out.len() != n || !lambda.is_finite() || lambda <= 0.0 {
        return false;
    }
    if n > MAX_SEMANTIC_EDGES {
        return false;
    }
    let mut active_idx = [0usize; MAX_SEMANTIC_EDGES];
    let mut n_act = 0usize;
    let mut p_sum = 0.0f32;
    for i in 0..n {
        let pi = p[i];
        let qi = q[i];
        if !pi.is_finite() || !qi.is_finite() || pi < 0.0 {
            return false;
        }
        out[i] = 0.0;
        if pi > 0.0 {
            active_idx[n_act] = i;
            n_act += 1;
            p_sum += pi;
        }
    }
    if n_act == 0 || p_sum <= 0.0 {
        return false;
    }
    active_idx[..n_act].sort_unstable_by(|&a, &b| q[b].total_cmp(&q[a]).then_with(|| a.cmp(&b)));
    let inv_p = 1.0 / p_sum;
    let mut cum_p = 0.0f32;
    let mut cum_pq = 0.0f32;
    let mut best_tau = q[active_idx[0]] + lambda;
    let mut found = false;
    for k in 0..n_act {
        let idx = active_idx[k];
        let pn = p[idx] * inv_p;
        cum_p += pn;
        cum_pq += pn * q[idx];
        let tau = (cum_pq - lambda * (1.0 - cum_p)) / cum_p;
        let next_ok = if k + 1 < n_act {
            q[active_idx[k + 1]] + lambda <= tau
        } else {
            true
        };
        if q[idx] + lambda > tau && next_ok {
            best_tau = tau;
            found = true;
            break;
        }
    }
    if !found {
        best_tau = cum_pq;
    }
    let mut out_sum = 0.0f32;
    for &idx in &active_idx[..n_act] {
        let pn = p[idx] * inv_p;
        let w = pn * (1.0 + (q[idx] - best_tau) / lambda).max(0.0);
        out[idx] = w;
        out_sum += w;
    }
    if !out_sum.is_finite() || out_sum <= 0.0 {
        return false;
    }
    let inv_out = 1.0 / out_sum;
    for v in &mut out[..n] {
        *v *= inv_out;
    }
    true
}

/// Finalist-only (`m = 2`, `min_cnt >= 8`, `K >= 8`) pooled-DOF cumulant-debiased SDE-ERM penalty.
/// Returns `[pen_0, pen_1]` (`<= 0.0`) added to finalist scores (`-0.5 * dro_beta * var_deb`).
pub(crate) fn compute_sde_erm_finalist_penalties(
    pq_sum: &[f64],
    pq_sum2: &[f64],
    pq_cnt: &[u32],
    k_particles: usize,
    n_root_edges: usize,
    ei0: usize,
    ei1: usize,
    dro_beta: f32,
) -> [f32; 2] {
    if !dro_beta.is_finite() || dro_beta <= 0.0 || k_particles < 8 {
        return [0.0, 0.0];
    }
    if ei0 >= n_root_edges || ei1 >= n_root_edges {
        return [0.0, 0.0];
    }
    let eis = [ei0, ei1];
    let mut within_ss = 0.0f64;
    let mut within_dof = 0u64;
    for &ei in &eis {
        let off = ei * k_particles;
        for k in 0..k_particles {
            let c = pq_cnt[off + k];
            if c < 8 {
                return [0.0, 0.0];
            }
            let cf = f64::from(c);
            let s = pq_sum[off + k];
            let s2 = pq_sum2[off + k];
            let ss = (s2 - (s * s) / cf).max(0.0);
            within_ss += ss;
            within_dof += u64::from(c - 1);
        }
    }
    if within_dof < 112 {
        return [0.0, 0.0];
    }
    let s2_pool = within_ss / (within_dof as f64);
    let mut pens = [0.0f32; 2];
    for (slot, &ei) in eis.iter().enumerate() {
        let off = ei * k_particles;
        let mut mean_q = 0.0f64;
        let mut mean_inv_n = 0.0f64;
        for k in 0..k_particles {
            let cf = f64::from(pq_cnt[off + k]);
            mean_q += pq_sum[off + k] / cf;
            mean_inv_n += 1.0 / cf;
        }
        let kf = k_particles as f64;
        mean_q /= kf;
        mean_inv_n /= kf;
        let mut var_between = 0.0f64;
        for k in 0..k_particles {
            let cf = f64::from(pq_cnt[off + k]);
            let qk = pq_sum[off + k] / cf;
            let d = qk - mean_q;
            var_between += d * d;
        }
        var_between /= (k_particles - 1) as f64;
        let var_deb = (var_between - s2_pool * mean_inv_n).max(0.0);
        pens[slot] = (-0.5 * f64::from(dro_beta) * var_deb) as f32;
    }
    pens
}

/// Root Quantal `ε`-Pooling: among visited finalists (`v >= max(max_v / 8, 8)`) within
/// `best_q - eps`, deterministically sample one action using quantal weights
/// `exp((q - best_q) / (eps * 0.5))` keyed by `(seed, root_state_hash)`.
/// Returns `None` when disabled or `< 2` finalists qualify.
pub(crate) fn select_quantal_eps_pool_action(
    finalists: &[(usize, f32, u32)],
    quantal_eps_pool: f32,
    seed: u32,
    root_state_hash: u64,
) -> Option<(usize, f32)> {
    if !quantal_eps_pool.is_finite() || quantal_eps_pool <= 0.0 || finalists.len() < 2 {
        return None;
    }
    let max_v = finalists.iter().map(|&(_, _, v)| v).max().unwrap_or(0);
    let min_v = (max_v / 8).max(8);
    let mut visited: [(usize, f32); MAX_SEMANTIC_EDGES] = [(0, 0.0); MAX_SEMANTIC_EDGES];
    let mut n_vis = 0usize;
    let mut best_q = f32::NEG_INFINITY;
    for &(a, q, v) in finalists {
        if v >= min_v && q.is_finite() && n_vis < MAX_SEMANTIC_EDGES {
            visited[n_vis] = (a, q);
            n_vis += 1;
            if q > best_q {
                best_q = q;
            }
        }
    }
    if n_vis < 2 || !best_q.is_finite() {
        return None;
    }
    let threshold = best_q - quantal_eps_pool;
    let mut pool: [(usize, f32); MAX_SEMANTIC_EDGES] = [(0, 0.0); MAX_SEMANTIC_EDGES];
    let mut n_pool = 0usize;
    for &(a, q) in &visited[..n_vis] {
        if q >= threshold {
            pool[n_pool] = (a, q);
            n_pool += 1;
        }
    }
    if n_pool < 2 {
        return None;
    }
    pool[..n_pool].sort_unstable_by_key(|&(a, _)| a);
    let temp = (quantal_eps_pool * 0.5).max(1e-6);
    let mut weights = [0.0f64; MAX_SEMANTIC_EDGES];
    let mut w_sum = 0.0f64;
    for i in 0..n_pool {
        let w = f64::from(((pool[i].1 - best_q) / temp).exp());
        weights[i] = w;
        w_sum += w;
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return None;
    }
    // SplitMix64 deterministic hash of `(root_state_hash, seed)`.
    let mut z = root_state_hash ^ (u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut target = u * w_sum;
    for i in 0..n_pool {
        if target < weights[i] || i + 1 == n_pool {
            return Some(pool[i]);
        }
        target -= weights[i];
    }
    Some(pool[n_pool - 1])
}

#[derive(Clone, Copy, Debug)]
struct PairedCrnStats {
    diff_std: f32,
    std_a: f32,
    std_b: f32,
    n_shared: u32,
}

fn paired_crn_stats(
    pq_sum: &[f64],
    pq_cnt: &[u32],
    k_particles: usize,
    n_root_edges: usize,
    ei_a: usize,
    ei_b: usize,
) -> Option<PairedCrnStats> {
    if k_particles == 0 || ei_a >= n_root_edges || ei_b >= n_root_edges || ei_a == ei_b {
        return None;
    }
    let off_a = ei_a * k_particles;
    let off_b = ei_b * k_particles;
    let mut n = 0u32;
    let mut mean_d = 0.0f64;
    let mut m2_d = 0.0f64;
    let mut mean_a = 0.0f64;
    let mut m2_a = 0.0f64;
    let mut mean_b = 0.0f64;
    let mut m2_b = 0.0f64;
    for p in 0..k_particles {
        let ca = pq_cnt[off_a + p];
        let cb = pq_cnt[off_b + p];
        if ca == 0 || cb == 0 {
            continue;
        }
        let qa = pq_sum[off_a + p] / (ca as f64);
        let qb = pq_sum[off_b + p] / (cb as f64);
        let d = qa - qb;
        n += 1;
        let nf = n as f64;
        let dd = d - mean_d;
        mean_d += dd / nf;
        m2_d += dd * (d - mean_d);
        let da = qa - mean_a;
        mean_a += da / nf;
        m2_a += da * (qa - mean_a);
        let db = qb - mean_b;
        mean_b += db / nf;
        m2_b += db * (qb - mean_b);
    }
    (n >= 6).then(|| {
        let inv = 1.0 / (n as f64);
        PairedCrnStats {
            diff_std: (m2_d * inv).max(0.0).sqrt() as f32,
            std_a: (m2_a * inv).max(0.0).sqrt() as f32,
            std_b: (m2_b * inv).max(0.0).sqrt() as f32,
            n_shared: n,
        }
    })
}

/// Challenger-attributed variance against a high-prior anchor so a high-variance anchor gamble
/// (e.g. `332044` hand swap) never penalizes a deterministic lower-variance challenger.
#[inline]
fn challenger_attributed_std(stats: PairedCrnStats) -> f32 {
    let va = stats.std_a * stats.std_a;
    let vb = stats.std_b * stats.std_b;
    let share = ((2.0 * va) / (va + vb + 1e-6)).clamp(0.0, 1.0);
    stats.diff_std.min(stats.std_a) * share
}

/// Decide whether to trigger an early stop during Sequential Halving.
/// Always blocks when the raw-Q leader is `def_penalized`, enforces Paired-CRN 99% LCB bounds on
/// every branch (including `early_blowout`), and restricts `early_high_conf` to eligible roots.
#[allow(clippy::too_many_arguments)]
fn adaptive_early_stop_reason(
    best_v: u32,
    second_v: u32,
    q_gap: f32,
    p_max: f32,
    best_matches_top_prior: bool,
    cur_paired_crn: Option<PairedCrnStats>,
    best_def_penalized: bool,
    allows_high_conf: bool,
    adaptive_budget: bool,
) -> Option<&'static str> {
    if best_def_penalized || !q_gap.is_finite() || best_v == 0 || second_v == 0 {
        return None;
    }
    let se_crn = if let Some(st) = cur_paired_crn {
        if !st.diff_std.is_finite() || st.n_shared < 6 {
            return None;
        }
        st.diff_std / (st.n_shared as f32).sqrt()
    } else {
        0.5 / (best_v.min(second_v) as f32).sqrt()
    };
    let lcb_gap = q_gap - 2.58 * se_crn;
    let high_var = cur_paired_crn.is_some_and(|st| !st.diff_std.is_finite() || st.diff_std > 0.28);
    let blowout = allows_high_conf
        && !high_var
        && best_v >= 256
        && second_v >= 256
        && q_gap > 0.40
        && lcb_gap > 0.20;
    let high_conf = allows_high_conf
        && !high_var
        && best_v >= 128
        && second_v >= 128
        && q_gap > 0.25
        && lcb_gap > 0.12
        && p_max > 0.92
        && best_matches_top_prior;
    if !adaptive_budget {
        return if high_conf {
            Some("early_high_conf")
        } else if blowout {
            Some("early_blowout")
        } else {
            None
        };
    }
    let low_var = cur_paired_crn.is_some_and(|st| st.diff_std.is_finite() && st.diff_std < 0.12);
    let early_low_var = low_var
        && best_v >= 128
        && second_v >= 128
        && q_gap > 0.22
        && lcb_gap > 0.14
        && best_matches_top_prior;
    if high_conf {
        Some("early_high_conf")
    } else if early_low_var {
        Some("early_low_var")
    } else if blowout {
        Some("early_blowout")
    } else {
        None
    }
}

/// Select `(anchor_lp, anchor_ei)` for [`high_var_prior_penalty`] from surviving finalists.
/// Prefers the highest-prior non-`def_penalized` survivor whenever one exists so a proven
/// opponent-lethal blunder (`def_pen = -0.18`) can never anchor a variance penalty against a safe
/// counter-move and overpower `def_pen`. Returns `None` when no eligible survivor has a finite
/// log-prior (preventing asymmetric phantom penalties).
fn high_var_prior_anchor(
    candidates: &[(usize, usize)],
    edge_root_lp: &[f32],
    def_penalized_edges: &[bool],
) -> Option<(f32, usize)> {
    let is_def_pen = |ei: usize| def_penalized_edges.get(ei).copied().unwrap_or(false);
    let any_safe = candidates.iter().any(|&(_, ei)| !is_def_pen(ei));
    let mut best: Option<(f32, usize)> = None;
    for &(_, ei) in candidates {
        if any_safe && is_def_pen(ei) {
            continue;
        }
        let lp = edge_root_lp[ei];
        if lp.is_finite() && best.is_none_or(|(blp, _)| lp > blp) {
            best = Some((lp, ei));
        }
    }
    best
}

/// Variance-coupled prior penalty for Final Selection on tactical (non-stochastic, non-init) roots.
/// Strictly `0.0` whenever `paired_q_std <= 0.25` (or unavailable), preserving all low-variance
/// tactical overrides and superhuman counter-intuitive lines. Above `0.25`, scales linearly with
/// inter-world disagreement against the highest-prior surviving candidate (capped at `-0.25 Q`)
/// so noisy `p ~ 1e-4` overrides cannot beat the policy prior on MC sampling noise alone, while
/// genuine large tactical gains (`ΔQ >= +0.30`) still win cleanly.
#[inline]
fn high_var_prior_penalty(
    surv_rel_lp: f32,
    paired_q_std: Option<f32>,
    skip_root_kind: bool,
) -> f32 {
    if skip_root_kind {
        return 0.0;
    }
    let Some(std) = paired_q_std else {
        return 0.0;
    };
    let excess = (std - 0.25).max(0.0);
    if excess <= 0.0 || !excess.is_finite() || !surv_rel_lp.is_finite() {
        return 0.0;
    }
    (0.20 * excess * surv_rel_lp.clamp(-12.0, 0.0)).clamp(-0.25, 0.0)
}

/// Bounded-prior Sequential Halving ranking score with phase-aware prior floor and extreme-OOD tail.
/// Caps relative log-prob penalty to `[-4, 0]` and decays prior influence as visits grow
/// so collapsed Action priors (`Δlp ≈ 15..20`) can never veto a demonstrably higher-Q move.
/// Beyond `root_rel_lp < ood_threshold` on Action roots, applies [`ood_tail_penalty`] to deter OOD value-hacking.
/// On high-noise stochastic roots (`SwitchHands` / `RerollDice`), keeps a `0.022` prior floor;
/// on `InitActives` (pre-R1 16-dice roll), keeps a mild `0.010` prior floor (max `-0.040 Q`)
/// so tiny-prior actions cannot win on MC sampling noise alone.
#[inline]
#[allow(clippy::too_many_arguments)]
fn halving_score_with_phase_and_ood(
    rel_lp: f32,
    root_rel_lp: f32,
    q: f32,
    visits: u32,
    max_visits: u32,
    stochastic_root: bool,
    prior_floor: f32,
    ood_threshold: f32,
) -> f32 {
    let bounded_lp = rel_lp.clamp(-4.0, 0.0);
    let ood_tail = ood_tail_penalty(root_rel_lp, stochastic_root, ood_threshold);
    if visits == 0 {
        return q + 0.1 * bounded_lp + ood_tail;
    }
    let base_prior_w = 0.08 / (1.0 + (max_visits as f32) / 8.0);
    let prior_w = base_prior_w.max(prior_floor);
    let lcb = 0.12 / (visits as f32).sqrt();
    q - lcb + prior_w * bounded_lp + ood_tail
}

#[cfg(test)]
#[inline]
fn halving_score_with_phase(
    rel_lp: f32,
    root_rel_lp: f32,
    q: f32,
    visits: u32,
    max_visits: u32,
    stochastic_root: bool,
    prior_floor: f32,
) -> f32 {
    halving_score_with_phase_and_ood(
        rel_lp,
        root_rel_lp,
        q,
        visits,
        max_visits,
        stochastic_root,
        prior_floor,
        DEFAULT_OOD_TAIL_THRESHOLD,
    )
}

#[cfg(test)]
#[inline]
fn halving_score(rel_lp: f32, q: f32, visits: u32, max_visits: u32) -> f32 {
    halving_score_with_phase(rel_lp, rel_lp, q, visits, max_visits, false, 0.0)
}

#[inline]
fn reroll_pool_key(pool: DicePoolV2) -> [u8; 7] {
    [
        pool.count_lane(1),
        pool.count_lane(2),
        pool.count_lane(3),
        pool.count_lane(4),
        pool.count_lane(5),
        pool.count_lane(6),
        pool.count_lane(7),
    ]
}

fn log_sum_exp(lps: &[f32]) -> f32 {
    let max_lp = lps
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_lp.is_finite() {
        return f32::NEG_INFINITY;
    }
    let sum: f32 = lps
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v - max_lp).exp())
        .sum();
    if sum > 0.0 && sum.is_finite() {
        max_lp + sum.ln()
    } else {
        max_lp
    }
}

/// Collapse equivalent `RerollDice` presets (`IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS`)
/// that reroll the exact same `DicePoolV2`, retaining the highest-logit representative and
/// aggregating log-prob (LSE) and edge prior mass.
fn dedup_reroll_candidates(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_lp: &mut [f32; ACTION_SPACE_SIZE],
    tree: &mut SoTree,
    candidates: &mut Vec<(usize, usize)>,
) {
    let obs_dice = game.state.players[(observer & 1) as usize].dice;
    let mut groups: BTreeMap<[u8; 7], Vec<(usize, usize)>> = BTreeMap::new();
    let mut kept: Vec<(usize, usize)> = Vec::with_capacity(candidates.len());

    for &(a, ei) in candidates.iter() {
        if (IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS).contains(&a) {
            let keep_mask = reroll_preset_to_keep_mask_v2(
                reg,
                &game.state,
                observer,
                (a - IDX_REROLL_BASE) as u8,
            );
            let key = reroll_pool_key(reroll_keep_mask_to_pool(obs_dice, keep_mask));
            groups.entry(key).or_default().push((a, ei));
        } else {
            kept.push((a, ei));
        }
    }

    for (_key, group) in groups {
        if group.len() == 1 {
            kept.push(group[0]);
            continue;
        }
        let mut best_a = group[0].0;
        let mut best_ei = group[0].1;
        let mut best_lp = if root_lp[best_a].is_finite() {
            root_lp[best_a]
        } else {
            f32::NEG_INFINITY
        };
        let mut prior_sum = 0.0f32;
        let mut lps = Vec::with_capacity(group.len());
        for &(a, ei) in &group {
            let lp = if root_lp[a].is_finite() {
                root_lp[a]
            } else {
                f32::NEG_INFINITY
            };
            lps.push(lp);
            prior_sum += tree.edges[ei].prior;
            if lp > best_lp || (lp == best_lp && a < best_a) {
                best_lp = lp;
                best_a = a;
                best_ei = ei;
            }
        }
        for &(a, ei) in &group {
            if a != best_a {
                root_lp[a] = f32::NEG_INFINITY;
                tree.edges[ei].prior = 0.0;
            }
        }
        root_lp[best_a] = log_sum_exp(&lps);
        tree.edges[best_ei].prior = prior_sum;
        kept.push((best_a, best_ei));
    }

    *candidates = kept;
}

/// Collapse equivalent `SwitchHands` mulligan masks (`IDX_MULLIGAN_BASE..IDX_REROLL_BASE`)
/// that keep the exact same ordered sequence of `(def_idx, att_sig, not_initial, is_revealed, vars)`
/// (preserving hand order and card state while collapsing adjacent identical unattached copies),
/// retaining the highest-logit representative and aggregating log-prob (LSE) and edge prior mass.
fn dedup_mulligan_candidates(
    game: &GameV2,
    observer: u8,
    root_lp: &mut [f32; ACTION_SPACE_SIZE],
    tree: &mut SoTree,
    candidates: &mut Vec<(usize, usize)>,
) {
    type MulliganCardKey = (DefIdx, u16, bool, bool, [i32; 4]);
    const EMPTY_KEY: MulliganCardKey = (INVALID_DEF, 0, false, false, [0; 4]);
    let p = &game.state.players[(observer & 1) as usize];
    let hand = p.hands.as_slice();
    let hlen = hand.len().min(5);
    let mut groups: BTreeMap<[MulliganCardKey; 5], Vec<(usize, usize)>> = BTreeMap::new();
    let mut kept: Vec<(usize, usize)> = Vec::with_capacity(candidates.len());

    for &(a, ei) in candidates.iter() {
        if (IDX_MULLIGAN_BASE..IDX_REROLL_BASE).contains(&a) {
            let mask = (a - IDX_MULLIGAN_BASE) as u8;
            let mut key = [EMPTY_KEY; 5];
            let mut k = 0usize;
            for (i, hc) in hand[..hlen].iter().enumerate() {
                if ((mask >> i) & 1) == 0 {
                    key[k] = (
                        hc.def_idx,
                        SemanticMoveKey::hand_card_att_sig(p, hc.uid),
                        hc.not_initial,
                        hc.is_revealed,
                        hc.vars,
                    );
                    k += 1;
                }
            }
            groups.entry(key).or_default().push((a, ei));
        } else {
            kept.push((a, ei));
        }
    }

    for (_key, group) in groups {
        if group.len() == 1 {
            kept.push(group[0]);
            continue;
        }
        let mut best_a = group[0].0;
        let mut best_ei = group[0].1;
        let mut best_lp = if root_lp[best_a].is_finite() {
            root_lp[best_a]
        } else {
            f32::NEG_INFINITY
        };
        let mut prior_sum = 0.0f32;
        let mut lps = Vec::with_capacity(group.len());
        for &(a, ei) in &group {
            let lp = if root_lp[a].is_finite() {
                root_lp[a]
            } else {
                f32::NEG_INFINITY
            };
            lps.push(lp);
            prior_sum += tree.edges[ei].prior;
            if lp > best_lp || (lp == best_lp && a < best_a) {
                best_lp = lp;
                best_a = a;
                best_ei = ei;
            }
        }
        for &(a, ei) in &group {
            if a != best_a {
                root_lp[a] = f32::NEG_INFINITY;
                tree.edges[ei].prior = 0.0;
            }
        }
        root_lp[best_a] = log_sum_exp(&lps);
        tree.edges[best_ei].prior = prior_sum;
        kept.push((best_a, best_ei));
    }

    *candidates = kept;
}

#[inline]
fn visible_var_value(ed: &EntityDefV2, vars: &[i32]) -> i32 {
    if ed.visible_var == u8::MAX {
        return 0;
    }
    for (slot, vc) in ed.var_configs.iter().enumerate() {
        if vc.var_id == ed.visible_var && slot < vars.len() {
            return vars[slot];
        }
    }
    0
}

/// Strictly public observer information-set hash for NA-ST-MPC Progressive Hedging.
/// ZERO hidden-info leak: NEVER mixes opponent unrevealed hand cards, opponent draw pile,
/// opponent `initial_pile_defs`, opponent dice faces (only `dice.total()`), opponent
/// `non_initial_played`, or observer's own draw pile order.
#[inline]
fn splitmix64_u64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn pub_infoset_hash(reg: &RegistryV2, state: &GameStateV2, observer: u8) -> u64 {
    pub_infoset_hash_inner(reg, state, observer, false)
}

fn pub_infoset_hash_inner(
    reg: &RegistryV2,
    state: &GameStateV2,
    observer: u8,
    commutative_sets: bool,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let me = (observer & 1) as usize;
    mix(&mut h, state.phase as u64);
    mix(&mut h, u64::from(state.round));
    mix(&mut h, u64::from(state.current_turn));
    mix(&mut h, u64::from(state.first_end_player));
    mix(&mut h, outcome_bucket_key(state) as u64);
    let ext = &state.extensions;
    for pi in 0..2usize {
        mix(
            &mut h,
            u64::from(ext.lyresong_is_first[pi])
                | (u64::from(ext.frostflake_used[pi]) << 1)
                | (u64::from(ext.lunar_reaction_count[pi]) << 2)
                | (u64::from(ext.rite_of_resurrection_count[pi]) << 18),
        );
        mix(
            &mut h,
            u64::from(ext.radiance_in_flux_count[pi])
                | (u64::from(ext.techniques_played_count[pi]) << 16)
                | (u64::from(ext.disposed_support_count[pi]) << 32)
                | (u64::from(ext.cold_water_play_card_count[pi]) << 48),
        );
        let dss = ext.disposed_support_and_summons[pi];
        mix(&mut h, u64::from(dss.0) | (u64::from(dss.1) << 16));
        mix(&mut h, ext.absorbed[pi].len() as u64);
        if commutative_sets {
            let mut acc = 0u64;
            for &el in ext.absorbed[pi].as_slice() {
                acc = acc.wrapping_add(splitmix64_u64(u64::from(el) ^ 0xA1));
            }
            mix(&mut h, acc);
        } else {
            for &el in ext.absorbed[pi].as_slice() {
                mix(&mut h, u64::from(el));
            }
        }
        mix(&mut h, ext.damage_types[pi].len() as u64);
        if commutative_sets {
            let mut acc = 0u64;
            for &dt in ext.damage_types[pi].as_slice() {
                acc = acc.wrapping_add(splitmix64_u64(u64::from(dt) ^ 0xD2));
            }
            mix(&mut h, acc);
        } else {
            for &dt in ext.damage_types[pi].as_slice() {
                mix(&mut h, u64::from(dt));
            }
        }
        if pi == me {
            mix(&mut h, ext.non_initial_played[pi].len() as u64);
            if commutative_sets {
                let mut acc = 0u64;
                for &d in ext.non_initial_played[pi].as_slice() {
                    acc = acc.wrapping_add(splitmix64_u64(u64::from(d) ^ 0xB3));
                }
                mix(&mut h, acc);
            } else {
                for &d in ext.non_initial_played[pi].as_slice() {
                    mix(&mut h, u64::from(d));
                }
            }
        }
        mix(&mut h, ext.card_played[pi].len() as u64);
        if commutative_sets {
            let mut acc = 0u64;
            for &d in ext.card_played[pi].as_slice() {
                acc = acc.wrapping_add(splitmix64_u64(u64::from(d) ^ 0xC4));
            }
            mix(&mut h, acc);
        } else {
            for &d in ext.card_played[pi].as_slice() {
                mix(&mut h, u64::from(d));
            }
        }
    }
    for (pi, p) in state.players.iter().enumerate() {
        mix(&mut h, p.round_skill_log.len() as u64);
        for rs in p.round_skill_log.as_slice() {
            mix(
                &mut h,
                u64::from(rs.char_def_idx) | (u64::from(rs.skill_idx) << 16),
            );
        }
        mix(&mut h, p.active_slot().unwrap_or(255) as u64);
        mix(&mut h, u64::from(p.dice.total()));
        // Strictly own dice lanes only; NEVER hash opponent hidden dice faces!
        if pi == me {
            for lane in 0..8 {
                mix(&mut h, u64::from(p.dice.count_lane(lane)));
            }
        }
        mix(
            &mut h,
            u64::from(p.declared_end)
                | (u64::from(p.legend_used) << 1)
                | (u64::from(p.can_charged) << 2)
                | (u64::from(p.has_defeated) << 3)
                | (u64::from(p.skip_next_turn) << 4)
                | ((p.plunging as u64) << 5)
                | (u64::from(p.defeated_switching) << 7),
        );
        for ch in &p.characters {
            mix(&mut h, u64::from(ch.def_idx));
            mix(&mut h, (ch.hp as u64) ^ ((ch.max_hp as u64) << 16));
            let (disp_en, disp_max) = retaim_core::encoder::char_disp_energy(reg, ch);
            mix(
                &mut h,
                (disp_en as u32 as u64)
                    ^ ((disp_max as u32 as u64) << 16)
                    ^ (u64::from(ch.alive) << 32)
                    ^ ((ch.aura as u64) << 40),
            );
            for &v in &ch.extra_vars {
                mix(&mut h, v as u64);
            }
            mix(&mut h, ch.entities.len() as u64);
            for ent in ch.entities.as_slice() {
                mix(&mut h, u64::from(ent.def_idx));
                mix_wire_safe_entity_vars(
                    &mut mix,
                    &mut h,
                    &reg.entities[usize::from(ent.def_idx)],
                    &ent.vars,
                    pi == me,
                );
            }
        }
        mix(&mut h, p.combat_statuses.len() as u64);
        for cs in p.combat_statuses.as_slice() {
            mix(&mut h, u64::from(cs.def_idx));
            mix_wire_safe_entity_vars(
                &mut mix,
                &mut h,
                &reg.entities[usize::from(cs.def_idx)],
                &cs.vars,
                pi == me,
            );
        }
        mix(&mut h, p.summons.len() as u64);
        for sm in p.summons.as_slice() {
            mix(&mut h, u64::from(sm.def_idx));
            mix_wire_safe_entity_vars(
                &mut mix,
                &mut h,
                &reg.entities[usize::from(sm.def_idx)],
                &sm.vars,
                pi == me,
            );
        }
        mix(&mut h, p.supports.len() as u64);
        for sp in p.supports.as_slice() {
            mix(&mut h, u64::from(sp.def_idx));
            mix_wire_safe_entity_vars(
                &mut mix,
                &mut h,
                &reg.entities[usize::from(sp.def_idx)],
                &sp.vars,
                pi == me,
            );
        }
        mix(&mut h, p.hands.len() as u64);
        mix(&mut h, p.pile.len() as u64);
        if pi == me {
            for hc in p.hands.as_slice() {
                mix(&mut h, u64::from(hc.def_idx));
                mix(&mut h, SemanticMoveKey::hand_card_att_sig(p, hc.uid) as u64);
                mix(&mut h, u64::from(hc.not_initial));
            }
        } else {
            for (slot, hc) in p.hands.as_slice().iter().enumerate() {
                if hc.is_revealed {
                    mix(&mut h, slot as u64);
                    mix(&mut h, u64::from(hc.def_idx));
                    mix(&mut h, u64::from(hc.not_initial));
                }
            }
        }
    }
    h.max(1)
}

#[inline]
fn mix_wire_safe_entity_vars(
    mix: &mut impl FnMut(&mut u64, u64),
    h: &mut u64,
    ed: &EntityDefV2,
    vars: &[i32],
    is_me: bool,
) {
    let vis = visible_var_value(ed, vars);
    mix(h, vis as u64);
    let vis_slot = ed
        .var_configs
        .iter()
        .position(|vc| vc.var_id == ed.visible_var)
        .unwrap_or(usize::MAX);
    let mut has_upr = false;
    let mut hint_icon = 0i32;
    let mut primary = (u8::MAX, 0i32);
    let mut secondary = (u8::MAX, 0i32);
    for (slot, vc) in ed.var_configs.iter().enumerate() {
        let Some(&val) = vars.get(slot) else {
            break;
        };
        if is_me {
            mix(h, u64::from(vc.var_id) | ((val as u32 as u64) << 32));
            continue;
        }
        let prio = match vc.var_id {
            VAR_USAGEPERROUND | VAR_USAGEPERROUND1 | VAR_USAGEPERROUND2 => {
                if val > 0 {
                    has_upr = true;
                }
                continue;
            }
            VAR_HINTICON => {
                hint_icon = val;
                continue;
            }
            VAR_EFFECT | VAR_FEROCITY | VAR_DAMAGEVALUE | VAR_ATK if slot != vis_slot => 0u8,
            VAR_SUPPORTS | VAR_PLAYEDCARD | VAR_DRAWNCARD | VAR_COUNT | VAR_SUMMONS
                if slot != vis_slot =>
            {
                1u8
            }
            VAR_EXTRAMAXHEALTH | VAR_HEALEDPTS | VAR_SHIELD if slot != vis_slot => 2u8,
            _ => continue,
        };
        if prio < primary.0 {
            secondary = primary;
            primary = (prio, val);
        } else if prio < secondary.0 {
            secondary = (prio, val);
        }
    }
    if !is_me {
        mix(h, u64::from(has_upr));
        mix(h, hint_icon as u32 as u64);
        mix(h, primary.1 as u32 as u64);
        mix(h, secondary.1 as u32 as u64);
    }
}

/// Strictly public observer merge key for `SoTree` DAG canonicalization (zero hidden-info leak).
/// Keeps FIFO-ordered zones (`supports`, `summons`, `combat_statuses`, `char.entities`) ordered
/// while hashing pure-set extensions (`absorbed`, `damage_types`, `card_played`, `non_initial_played[me]`)
/// order-invariantly, and mixes `cur_bits`, `public_played_buckets[opp]`, own `hc.vars`,
/// `WaitingV2` prompt payload, and `ContStack` signature.
pub(crate) fn obs_merge_key(reg: &RegistryV2, game: &GameV2, observer: u8, cur_bits: u128) -> u64 {
    let me = (observer & 1) as usize;
    let opp = me ^ 1;
    let mut h = pub_infoset_hash_inner(reg, &game.state, observer, true);
    h = fnv1a_u64_mix(h, cur_bits as u64);
    h = fnv1a_u64_mix(h, (cur_bits >> 64) as u64);
    for &b in &game.state.public_played_buckets[opp] {
        h = fnv1a_u64_mix(h, u64::from(b));
    }
    h = fnv1a_u64_mix(h, u64::from(game.allow_tuning_any_dice[me]));
    h = fnv1a_u64_mix(h, u64::from(game.state.round_first_player));
    // Public attachments on board entities and public hand-hosted attachments (never unrevealed opp defs).
    for (pi, p) in game.state.players.iter().enumerate() {
        for ch in &p.characters {
            h = fnv1a_u64_mix(h, SemanticMoveKey::hand_card_att_sig(p, ch.uid) as u64);
            for ent in ch.entities.as_slice() {
                h = fnv1a_u64_mix(h, SemanticMoveKey::hand_card_att_sig(p, ent.uid) as u64);
            }
        }
        for cs in p.combat_statuses.as_slice() {
            h = fnv1a_u64_mix(h, SemanticMoveKey::hand_card_att_sig(p, cs.uid) as u64);
        }
        for sm in p.summons.as_slice() {
            h = fnv1a_u64_mix(h, SemanticMoveKey::hand_card_att_sig(p, sm.uid) as u64);
        }
        for sp in p.supports.as_slice() {
            h = fnv1a_u64_mix(h, SemanticMoveKey::hand_card_att_sig(p, sp.uid) as u64);
        }
        if pi != me {
            for (slot, hc) in p.hands.as_slice().iter().enumerate() {
                let att_sig = SemanticMoveKey::hand_card_att_sig(p, hc.uid);
                if att_sig != 0 {
                    h = fnv1a_u64_mix(h, ((slot as u64) << 16) | u64::from(att_sig));
                }
            }
        } else {
            // Commutative hash of own same-turn removed entities (zero opp hidden info).
            h = fnv1a_u64_mix(h, p.removed_entities.len() as u64);
            let mut rm_acc = 0u64;
            for rm in p.removed_entities.as_slice() {
                let mut rh = fnv1a_u64_mix(
                    0xcbf2_9ce4_8422_2325u64,
                    u64::from(rm.def_idx)
                        | (u64::from(rm.not_initial) << 16)
                        | (u64::from(rm.snapshot_dice_cost) << 24),
                );
                for &v in &rm.vars {
                    rh = fnv1a_u64_mix(rh, v as u32 as u64);
                }
                rm_acc = rm_acc.wrapping_add(splitmix64_u64(rh));
            }
            h = fnv1a_u64_mix(h, rm_acc);
        }
    }
    // Public combat logs inside the current phase (both sides observe damage/reaction events).
    for p in &game.state.players {
        h = fnv1a_u64_mix(h, p.phase_damage_log.len() as u64);
        for d in p.phase_damage_log.as_slice() {
            h = fnv1a_u64_mix(
                h,
                u64::from(d.target_def_idx)
                    | (u64::from(d.target_who) << 16)
                    | (u64::from(d.flags) << 24)
                    | (u64::from(d.dmg_types_mask) << 32)
                    | (u64::from(d.total_value as u16) << 48),
            );
        }
        h = fnv1a_u64_mix(h, p.phase_reaction_log.len() as u64);
        for r in p.phase_reaction_log.as_slice() {
            h = fnv1a_u64_mix(
                h,
                u64::from(r.via_who)
                    | (u64::from(r.target_who) << 8)
                    | (u64::from(r.target_slot) << 16)
                    | (u64::from(r.from_damage) << 24)
                    | (u64::from(r.reaction) << 32)
                    | (u64::from(r.caller_def_id) << 48),
            );
        }
    }
    for hc in game.state.players[me].hands.as_slice() {
        h = fnv1a_u64_mix(h, u64::from(hc.is_revealed));
        for &v in &hc.vars {
            h = fnv1a_u64_mix(h, v as u64);
        }
    }
    match game.state.waiting {
        WaitingV2::SelectCard {
            candidates, count, ..
        } => {
            h = fnv1a_u64_mix(h, u64::from(count));
            let n = usize::from(count).min(candidates.len());
            for &c in &candidates[..n] {
                h = fnv1a_u64_mix(h, u64::from(c));
            }
        }
        WaitingV2::SelectOption { count, .. } => {
            h = fnv1a_u64_mix(h, u64::from(count));
        }
        // Only hash OWN `RerollDice.remaining`; NEVER hash opponent's hidden reroll count!
        WaitingV2::RerollDice { who, remaining } if (who as usize) == me => {
            h = fnv1a_u64_mix(h, u64::from(remaining));
        }
        _ => {}
    }
    let stack_sig = (game.stack.frames_len() as u64)
        | ((game.stack.pending_request_tag() as u64) << 16)
        | ((game.state.prev_phase.map_or(255u8, |p| p as u8) as u64) << 24);
    fnv1a_u64_mix(h, stack_sig).max(1)
}

/// Partition hash for opponent child nodes under `public_obs_merge == true`.
/// Called ONLY on determinized particle states when transitioning to `next_actor != root_actor`;
/// opponent nodes remain strictly `particle_id`-partitioned and NEVER enter `obs_dag_table`,
/// so observer DAG merging incurs zero hidden-info leak and zero `opp_unseen_appended` collisions.
fn opp_private_route_hash(game: &GameV2, opp_actor: u8, cur_bits: u128, include_rng: bool) -> u64 {
    let opp = (opp_actor & 1) as usize;
    let p = &game.state.players[opp];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a_u64_mix(h, cur_bits as u64);
    h = fnv1a_u64_mix(h, (cur_bits >> 64) as u64);
    h = fnv1a_u64_mix(h, p.active_slot().unwrap_or(255) as u64);
    h = fnv1a_u64_mix(
        h,
        u64::from(p.declared_end)
            | (u64::from(p.legend_used) << 1)
            | (u64::from(p.can_charged) << 2)
            | (u64::from(p.has_defeated) << 3)
            | (u64::from(p.skip_next_turn) << 4)
            | ((p.plunging as u64) << 5)
            | (u64::from(p.defeated_switching) << 7)
            | (u64::from(game.allow_tuning_any_dice[opp]) << 8),
    );
    for lane in 0..8 {
        h = fnv1a_u64_mix(h, u64::from(p.dice.count_lane(lane)));
    }
    h = fnv1a_u64_mix(h, p.pile.len() as u64);
    h = fnv1a_u64_mix(h, p.hands.len() as u64);
    for hc in p.hands.as_slice() {
        h = fnv1a_u64_mix(
            h,
            u64::from(hc.def_idx)
                | (u64::from(SemanticMoveKey::hand_card_att_sig(p, hc.uid)) << 16)
                | (u64::from(hc.not_initial) << 32)
                | (u64::from(hc.is_revealed) << 33),
        );
        for &v in &hc.vars {
            h = fnv1a_u64_mix(h, v as u32 as u64);
        }
    }
    for ch in &p.characters {
        h = fnv1a_u64_mix(h, u64::from(ch.def_idx));
        h = fnv1a_u64_mix(h, (ch.hp as u32 as u64) | ((ch.energy as u32 as u64) << 16));
        h = fnv1a_u64_mix(h, u64::from(ch.alive) | ((ch.aura as u64) << 8));
        for &v in &ch.extra_vars {
            h = fnv1a_u64_mix(h, v as u32 as u64);
        }
        h = fnv1a_u64_mix(h, ch.entities.len() as u64);
        for ent in ch.entities.as_slice() {
            h = fnv1a_u64_mix(h, u64::from(ent.def_idx));
            for &v in &ent.vars {
                h = fnv1a_u64_mix(h, v as u32 as u64);
            }
        }
    }
    h = fnv1a_u64_mix(h, p.combat_statuses.len() as u64);
    for cs in p.combat_statuses.as_slice() {
        h = fnv1a_u64_mix(h, u64::from(cs.def_idx));
        for &v in &cs.vars {
            h = fnv1a_u64_mix(h, v as u32 as u64);
        }
    }
    h = fnv1a_u64_mix(h, p.summons.len() as u64);
    for sm in p.summons.as_slice() {
        h = fnv1a_u64_mix(h, u64::from(sm.def_idx));
        for &v in &sm.vars {
            h = fnv1a_u64_mix(h, v as u32 as u64);
        }
    }
    h = fnv1a_u64_mix(h, p.supports.len() as u64);
    for sp in p.supports.as_slice() {
        h = fnv1a_u64_mix(h, u64::from(sp.def_idx));
        for &v in &sp.vars {
            h = fnv1a_u64_mix(h, v as u32 as u64);
        }
    }
    h = fnv1a_u64_mix(h, p.attachments.len() as u64);
    for att in p.attachments.as_slice() {
        h = fnv1a_u64_mix(
            h,
            u64::from(att.host_uid.0)
                | (u64::from(att.def_idx) << 16)
                | ((att.layer as u32 as u64) << 32),
        );
    }
    match game.state.waiting {
        WaitingV2::SelectCard {
            candidates,
            count,
            kind,
            ..
        } => {
            h = fnv1a_u64_mix(h, u64::from(count) | (u64::from(kind) << 8));
            let n = usize::from(count).min(candidates.len());
            for &c in &candidates[..n] {
                h = fnv1a_u64_mix(h, u64::from(c));
            }
        }
        WaitingV2::SelectOption { count, .. } => {
            h = fnv1a_u64_mix(h, u64::from(count));
        }
        WaitingV2::RerollDice { remaining, .. } => {
            h = fnv1a_u64_mix(h, u64::from(remaining));
        }
        WaitingV2::ChooseActive { is_init, .. } => {
            h = fnv1a_u64_mix(h, u64::from(is_init));
        }
        _ => {}
    }
    h = fnv1a_u64_mix(h, u64::from(game.state.first_end_player));
    h = fnv1a_u64_mix(h, u64::from(game.state.round_first_player));
    let ext = &game.state.extensions;
    h = fnv1a_u64_mix(h, ext.non_initial_played[opp].len() as u64);
    for &d in ext.non_initial_played[opp].as_slice() {
        h = fnv1a_u64_mix(h, u64::from(d));
    }
    h = fnv1a_u64_mix(h, p.removed_entities.len() as u64);
    for rm in p.removed_entities.as_slice() {
        h = fnv1a_u64_mix(
            h,
            u64::from(rm.def_idx)
                | (u64::from(rm.not_initial) << 16)
                | (u64::from(rm.snapshot_dice_cost) << 24),
        );
        for &v in &rm.vars {
            h = fnv1a_u64_mix(h, v as u32 as u64);
        }
    }
    // Mix public board target signature of `opp ^ 1` so `sub_target` `SemanticMoveKey`s
    // cannot collide even when `include_rng == false` (`resample_rng_per_wave == true`).
    let p_other = &game.state.players[opp ^ 1];
    h = fnv1a_u64_mix(h, p_other.active_slot().unwrap_or(255) as u64);
    for ch in &p_other.characters {
        h = fnv1a_u64_mix(
            h,
            u64::from(ch.def_idx) | (u64::from(ch.alive) << 16) | ((ch.hp as u32 as u64) << 24),
        );
    }
    h = fnv1a_u64_mix(h, p_other.summons.len() as u64);
    for sm in p_other.summons.as_slice() {
        h = fnv1a_u64_mix(h, u64::from(sm.def_idx));
    }
    h = fnv1a_u64_mix(h, p_other.supports.len() as u64);
    for sp in p_other.supports.as_slice() {
        h = fnv1a_u64_mix(h, u64::from(sp.def_idx));
    }
    let stack_sig = (game.stack.frames_len() as u64)
        | ((game.stack.pending_request_tag() as u64) << 16)
        | ((game.state.prev_phase.map_or(255u8, |ph| ph as u8) as u64) << 24);
    h = fnv1a_u64_mix(h, stack_sig);
    if include_rng {
        h = fnv1a_u64_mix(h, u64::from(game.state.rng.raw_state()));
    }
    h
}

#[inline]
fn lethal_dfs_priority(action_idx: usize) -> u8 {
    match action_idx {
        IDX_SKILL_BASE..IDX_PLAY_BASE | IDX_TECHNIQUE => 0,
        IDX_PLAY_BASE..IDX_TUNE_BASE => 1,
        IDX_SWITCH_BASE..IDX_SKILL_BASE => 2,
        IDX_TUNE_BASE..IDX_DECLARE_END => 3,
        IDX_DECLARE_END => 4,
        _ => 5,
    }
}

/// FNV-1a hash of the observer-visible deterministic combat state (zero hidden-info peeking).
fn hash_lethal_state(reg: &RegistryV2, state: &GameStateV2, observer: u8) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, state.phase as u64);
    mix(&mut h, u64::from(state.round));
    mix(&mut h, u64::from(state.current_turn));
    mix(&mut h, u64::from(state.first_end_player));
    mix(&mut h, outcome_bucket_key(state) as u64);
    let ext = &state.extensions;
    for pi in 0..2usize {
        mix(
            &mut h,
            u64::from(ext.lyresong_is_first[pi])
                | (u64::from(ext.frostflake_used[pi]) << 1)
                | (u64::from(ext.lunar_reaction_count[pi]) << 2)
                | (u64::from(ext.rite_of_resurrection_count[pi]) << 18),
        );
        mix(
            &mut h,
            u64::from(ext.radiance_in_flux_count[pi])
                | (u64::from(ext.techniques_played_count[pi]) << 16)
                | (u64::from(ext.disposed_support_count[pi]) << 32)
                | (u64::from(ext.cold_water_play_card_count[pi]) << 48),
        );
        let dss = ext.disposed_support_and_summons[pi];
        mix(&mut h, u64::from(dss.0) | (u64::from(dss.1) << 16));
        mix(&mut h, ext.absorbed[pi].len() as u64);
        for &el in ext.absorbed[pi].as_slice() {
            mix(&mut h, u64::from(el));
        }
        mix(&mut h, ext.damage_types[pi].len() as u64);
        for &dt in ext.damage_types[pi].as_slice() {
            mix(&mut h, u64::from(dt));
        }
        if pi == (observer & 1) as usize {
            mix(&mut h, ext.non_initial_played[pi].len() as u64);
            let mut nip_acc = 0u64;
            for &d in ext.non_initial_played[pi].as_slice() {
                let mut dh = 0xcbf2_9ce4_8422_2325u64;
                mix(&mut dh, u64::from(d));
                nip_acc = nip_acc.wrapping_add(dh);
            }
            mix(&mut h, nip_acc);
        }
        mix(&mut h, ext.card_played[pi].len() as u64);
        let mut cp_acc = 0u64;
        for &d in ext.card_played[pi].as_slice() {
            let mut dh = 0xcbf2_9ce4_8422_2325u64;
            mix(&mut dh, u64::from(d));
            cp_acc = cp_acc.wrapping_add(dh);
        }
        mix(&mut h, cp_acc);
    }
    for (pi, p) in state.players.iter().enumerate() {
        mix(&mut h, p.round_skill_log.len() as u64);
        for rs in p.round_skill_log.as_slice() {
            mix(
                &mut h,
                u64::from(rs.char_def_idx) | (u64::from(rs.skill_idx) << 16),
            );
        }
        let active_slot = p.active_slot().unwrap_or(255) as u64;
        mix(&mut h, active_slot);
        mix(&mut h, u64::from(p.dice.total()));
        for lane in 0..8 {
            mix(&mut h, u64::from(p.dice.count_lane(lane)));
        }
        mix(
            &mut h,
            u64::from(p.declared_end)
                | (u64::from(p.legend_used) << 1)
                | (u64::from(p.can_charged) << 2)
                | (u64::from(p.has_defeated) << 3)
                | (u64::from(p.skip_next_turn) << 4)
                | ((p.plunging as u64) << 5)
                | (u64::from(p.defeated_switching) << 7),
        );
        mix(&mut h, p.phase_damage_log.len() as u64);
        for d in p.phase_damage_log.as_slice() {
            mix(
                &mut h,
                u64::from(d.target_who)
                    | (u64::from(d.target_def_idx) << 8)
                    | (u64::from(d.flags) << 24)
                    | (u64::from(d.dmg_types_mask) << 32)
                    | (u64::from(d.total_value as u16) << 48),
            );
        }
        mix(&mut h, p.phase_reaction_log.len() as u64);
        for r in p.phase_reaction_log.as_slice() {
            mix(
                &mut h,
                u64::from(r.via_who)
                    | (u64::from(r.target_who) << 8)
                    | (u64::from(r.target_slot) << 16)
                    | (u64::from(r.from_damage) << 24)
                    | (u64::from(r.reaction) << 32),
            );
            mix(&mut h, u64::from(r.caller_def_id));
        }
        mix(&mut h, p.removed_entities.len() as u64);
        // Order-independent commutative hash of same-turn `removed_entities` (all v2 queries
        // look up by `uid`, never by order), so commuting PlayCard/Tune paths share TT hits.
        let mut rm_acc = 0u64;
        for rm in p.removed_entities.as_slice() {
            let mut rh = 0xcbf2_9ce4_8422_2325u64;
            mix(
                &mut rh,
                u64::from(rm.def_idx)
                    | (u64::from(rm.not_initial) << 16)
                    | (u64::from(rm.snapshot_dice_cost) << 24),
            );
            for &v in &rm.vars {
                mix(&mut rh, v as u64);
            }
            rm_acc = rm_acc.wrapping_add(rh);
        }
        mix(&mut h, rm_acc);
        for ch in &p.characters {
            mix(&mut h, u64::from(ch.def_idx));
            mix(&mut h, (ch.hp as u64) ^ ((ch.max_hp as u64) << 16));
            let (disp_en, disp_max) = retaim_core::encoder::char_disp_energy(reg, ch);
            mix(
                &mut h,
                (disp_en as u32 as u64)
                    ^ ((disp_max as u32 as u64) << 16)
                    ^ (u64::from(ch.alive) << 32)
                    ^ ((ch.aura as u64) << 40),
            );
            for &v in &ch.extra_vars {
                mix(&mut h, v as u64);
            }
            mix(&mut h, ch.entities.len() as u64);
            for ent in ch.entities.as_slice() {
                mix(&mut h, u64::from(ent.def_idx));
                for &v in &ent.vars {
                    mix(&mut h, v as u64);
                }
            }
        }
        mix(&mut h, p.combat_statuses.len() as u64);
        for cs in p.combat_statuses.as_slice() {
            mix(&mut h, u64::from(cs.def_idx));
            for &v in &cs.vars {
                mix(&mut h, v as u64);
            }
        }
        mix(&mut h, p.summons.len() as u64);
        for sm in p.summons.as_slice() {
            mix(&mut h, u64::from(sm.def_idx));
            for &v in &sm.vars {
                mix(&mut h, v as u64);
            }
        }
        mix(&mut h, p.supports.len() as u64);
        for sp in p.supports.as_slice() {
            mix(&mut h, u64::from(sp.def_idx));
            for &v in &sp.vars {
                mix(&mut h, v as u64);
            }
        }
        mix(&mut h, p.hands.len() as u64);
        mix(&mut h, p.pile.len() as u64);
        if pi == (observer & 1) as usize {
            for hc in p.hands.as_slice() {
                mix(&mut h, u64::from(hc.def_idx));
                mix(&mut h, SemanticMoveKey::hand_card_att_sig(p, hc.uid) as u64);
                mix(&mut h, u64::from(hc.not_initial));
                for &v in &hc.vars {
                    mix(&mut h, v as u64);
                }
            }
        }
    }
    h
}

const TUNE_TRIGGER_MASK: u64 =
    TriggerOn::OnDispose.bit() | TriggerOn::OnAction.bit() | MODIFY_ACTION_BITS;

#[inline]
fn skill_may_react_to_tune(sdef: &SkillDefV2) -> bool {
    match sdef.trigger_on {
        TriggerOn::OnDispose => matches!(
            sdef.detailed_event,
            DetailedEvent::Raw | DetailedEvent::DiscardOrTuneCard | DetailedEvent::SelfDispose
        ),
        TriggerOn::OnAction => matches!(
            sdef.detailed_event,
            DetailedEvent::Raw | DetailedEvent::Action
        ),
        t if (t.bit() & MODIFY_ACTION_BITS) != 0 => matches!(
            sdef.detailed_event,
            DetailedEvent::Raw
                | DetailedEvent::AddDice
                | DetailedEvent::DeductElementDice
                | DetailedEvent::DeductOmniDice
        ),
        _ => false,
    }
}

/// Strictly public / observer-visible check for any live skill on board (or observer's hand)
/// that could react to or modify an `ElementalTuning` action. Zero per-card hacks, zero hidden-info leak.
fn has_tune_side_effect_listener(reg: &RegistryV2, state: &GameStateV2, observer: u8) -> bool {
    let me = (observer & 1) as usize;
    for (pi, p) in state.players.iter().enumerate() {
        if !p.listen_dirty && (p.listen_mask & TUNE_TRIGGER_MASK) == 0 {
            continue;
        }
        for ch in &p.characters {
            if !ch.alive {
                continue;
            }
            let cdef = &reg.characters[usize::from(ch.def_idx)];
            if (cdef.listen_mask & TUNE_TRIGGER_MASK) != 0
                && cdef
                    .all_skills
                    .iter()
                    .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
            {
                return true;
            }
            for ent in ch.entities.as_slice() {
                let ed = &reg.entities[usize::from(ent.def_idx)];
                if (ed.listen_mask & TUNE_TRIGGER_MASK) != 0
                    && ed
                        .skills
                        .iter()
                        .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
                {
                    return true;
                }
            }
        }
        for ent in p.combat_statuses.as_slice() {
            let ed = &reg.entities[usize::from(ent.def_idx)];
            if (ed.listen_mask & TUNE_TRIGGER_MASK) != 0
                && ed
                    .skills
                    .iter()
                    .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
            {
                return true;
            }
        }
        for ent in p.summons.as_slice() {
            let ed = &reg.entities[usize::from(ent.def_idx)];
            if (ed.listen_mask & TUNE_TRIGGER_MASK) != 0
                && ed
                    .skills
                    .iter()
                    .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
            {
                return true;
            }
        }
        for ent in p.supports.as_slice() {
            let ed = &reg.entities[usize::from(ent.def_idx)];
            if (ed.listen_mask & TUNE_TRIGGER_MASK) != 0
                && ed
                    .skills
                    .iter()
                    .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
            {
                return true;
            }
        }
        if pi == me && (p.listen_dirty || (p.hand_pile_listen_mask & TUNE_TRIGGER_MASK) != 0) {
            for hc in p.hands.as_slice() {
                let ed = &reg.entities[usize::from(hc.def_idx)];
                if (ed.hand_listen_mask & TUNE_TRIGGER_MASK) != 0
                    && ed
                        .skills
                        .iter()
                        .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// True iff tuning `hc` from hand cannot itself fire a hand-enabled dispose/action/modify trigger
/// or attachment tuning override.
#[inline]
fn is_pure_tune_card(reg: &RegistryV2, p: &PlayerStateV2, hc: &CardInst) -> bool {
    if SemanticMoveKey::hand_card_att_sig(p, hc.uid) != 0 {
        return false;
    }
    let ed = &reg.entities[usize::from(hc.def_idx)];
    if (ed.hand_listen_mask & TUNE_TRIGGER_MASK) == 0 {
        return true;
    }
    !ed.skills
        .iter()
        .any(|&si| skill_may_react_to_tune(&reg.skills[usize::from(si)]))
}

/// True iff `hc` can NEVER be played as a `PlayCard` by `p`'s team (wrong weapon type for all 3
/// characters, talent for a character not on the team, or `INVALID_SKILL`) AND has no hand
/// listeners or attachments. Two such cards with identical `(kind, non-weapon tags, base_cost, not_initial)`
/// are 100% functionally indistinguishable as pure elemental-tuning fodder.
#[inline]
fn perm_fodder_fudge_key(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    hc: &CardInst,
) -> Option<(u8, u128, u8, bool)> {
    if SemanticMoveKey::hand_card_att_sig(p, hc.uid) != 0 {
        return None;
    }
    let ed = &reg.entities[usize::from(hc.def_idx)];
    if ed.hand_listen_mask != 0 {
        return None;
    }
    let unplayable = if ed.play_skill == INVALID_SKILL {
        true
    } else if (ed.tags & tag_bit::WEAPON) != 0 {
        let card_w = ed.tags & tag_bit::WEAPON_MASK;
        !p.characters.iter().any(|ch| {
            reg.characters
                .get(usize::from(ch.def_idx))
                .is_some_and(|cd| (cd.tags & card_w) != 0)
        })
    } else if let Some(req_cid) = talent_required_char_id(ed) {
        !p.characters.iter().any(|ch| {
            reg.characters
                .get(usize::from(ch.def_idx))
                .is_some_and(|cd| cd.official_id == req_cid)
        })
    } else {
        false
    };
    if !unplayable {
        return None;
    }
    let base_cost = reg
        .skills
        .get(usize::from(ed.play_skill))
        .and_then(|s| s.init_cfg)
        .map_or(0u8, |ic| ic.required_cost.dice_total());
    // Weapon sub-tags (Polearm/Sword/etc.) are never inspected by hand queries on unplayable cards;
    // keep the generic `WEAPON` bit and all non-weapon tags plus `base_cost` and `not_initial`.
    Some((
        ed.kind as u8,
        ed.tags & !tag_bit::WEAPON_MASK,
        base_cost,
        hc.not_initial,
    ))
}

/// Dynamic post-step verification that an `ElementalTuning` step strictly swapped 1 hand card +
/// 1 burned die for 1 gained die without altering any board entity, HP, energy, or trigger counters.
fn is_pure_tune_transition(before: &GameStateV2, after: &GameStateV2, observer: u8) -> bool {
    if !matches!(after.waiting, WaitingV2::Action { who } if who == observer) {
        return false;
    }
    let me = (observer & 1) as usize;
    let p_b = &before.players[me];
    let p_a = &after.players[me];
    if p_a.hands.len() + 1 != p_b.hands.len() || p_a.dice.total() != p_b.dice.total() {
        return false;
    }
    for pi in 0..2usize {
        let pb = &before.players[pi];
        let pa = &after.players[pi];
        if pa.active_char_uid != pb.active_char_uid
            || pa.supports.len() != pb.supports.len()
            || pa.summons.len() != pb.summons.len()
            || pa.combat_statuses.len() != pb.combat_statuses.len()
            || pa.phase_damage_log.len() != pb.phase_damage_log.len()
            || pa.phase_reaction_log.len() != pb.phase_reaction_log.len()
        {
            return false;
        }
        for ci in 0..3 {
            let cb = &pb.characters[ci];
            let ca = &pa.characters[ci];
            if ca.hp != cb.hp
                || ca.energy != cb.energy
                || ca.alive != cb.alive
                || ca.aura != cb.aura
                || ca.extra_vars != cb.extra_vars
                || ca.entities.len() != cb.entities.len()
            {
                return false;
            }
            for (eb, ea) in cb.entities.as_slice().iter().zip(ca.entities.as_slice()) {
                if eb.def_idx != ea.def_idx || eb.vars != ea.vars {
                    return false;
                }
            }
        }
        for (eb, ea) in pb.supports.as_slice().iter().zip(pa.supports.as_slice()) {
            if eb.def_idx != ea.def_idx || eb.vars != ea.vars {
                return false;
            }
        }
        for (eb, ea) in pb.summons.as_slice().iter().zip(pa.summons.as_slice()) {
            if eb.def_idx != ea.def_idx || eb.vars != ea.vars {
                return false;
            }
        }
        for (eb, ea) in pb
            .combat_statuses
            .as_slice()
            .iter()
            .zip(pa.combat_statuses.as_slice())
        {
            if eb.def_idx != ea.def_idx || eb.vars != ea.vars {
                return false;
            }
        }
    }
    true
}

#[inline]
const fn mix_por_tt_key(state_hash: u64, prev_def: DefIdx, prev_uid: u16) -> u64 {
    let k = (prev_def as u64) | ((prev_uid as u64) << 16) | (1u64 << 63);
    (state_hash ^ k).wrapping_mul(0x0000_0100_0000_01b3)
}

struct LethalSolverCtx<'a> {
    reg: &'a RegistryV2,
    root_game: &'a GameV2,
    observer: u8,
    root_bits: u128,
    nodes_left: usize,
    time_cap: Instant,
    aborted: bool,
    hit_depth_limit: bool,
    failed_depth: HashMap<u64, u8>,
    scratch: Vec<GameV2>,
}

/// Re-verify a single-ply RNG-advancing terminal win across 24 independent RNG seeds
/// (probability of a 2/3 gamble passing all 24 seeds is `5.9e-5`), strictly requiring zero
/// pile-length change on every seed so hidden draw piles are never peeked.
#[allow(clippy::too_many_arguments)]
fn verify_rng_invariant_1ply_win(
    reg: &RegistryV2,
    base: &GameV2,
    act: Action,
    sub_target: u8,
    observer: u8,
    p0_pile: usize,
    p1_pile: usize,
    rng_before: RngV2,
) -> bool {
    const SEEDS: u64 = 24;
    let base_word = rng_before.raw_state() as u64;
    let mut probe = *base;
    for k in 1..=SEEDS {
        let mixed = base_word
            .wrapping_add(k.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(17)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let seed = ((mixed >> 32) ^ mixed) as u32;
        base.clone_into(&mut probe);
        probe.state.rng = RngV2::new_exact(seed.max(1));
        probe.step_rl_sub(reg, act, sub_target);
        if probe.state.players[0].pile.len() != p0_pile
            || probe.state.players[1].pile.len() != p1_pile
            || !probe.state.is_terminal()
            || probe.state.winner != observer
        {
            return false;
        }
    }
    true
}

impl<'a> LethalSolverCtx<'a> {
    #[inline]
    fn get_game(&self, sp: Option<usize>) -> &GameV2 {
        match sp {
            None => self.root_game,
            Some(i) => &self.scratch[i],
        }
    }

    #[inline]
    fn clone_into_next(&mut self, src_sp: Option<usize>) -> usize {
        let dst_sp = src_sp.map_or(0, |i| i + 1);
        if dst_sp >= self.scratch.len() {
            self.scratch.push(*self.root_game);
        }
        let (src_ref, dst_ref) = match src_sp {
            None => (self.root_game, &mut self.scratch[dst_sp]),
            Some(i) => {
                let (left, right) = self.scratch.split_at_mut(dst_sp);
                (&left[i], &mut right[0])
            }
        };
        src_ref.clone_into(dst_ref);
        dst_sp
    }

    /// Resolve a `WaitingV2::ChooseActive` continuation:
    /// - opponent choice: forced lethal iff ALL legal standbys lead to lethal (`∀`)
    /// - observer choice: forced lethal iff ANY legal standby leads to lethal (`∃`)
    #[allow(clippy::too_many_arguments)]
    fn solve_choose_active_best(
        &mut self,
        cur_sp: Option<usize>,
        chooser: u8,
        rem_depth: usize,
        prompt_depth: u8,
        p0_pile: usize,
        p1_pile: usize,
        rng_before: RngV2,
    ) -> Option<(usize, u8)> {
        if prompt_depth >= 4 {
            return None;
        }
        if self.nodes_left == 0 || Instant::now() >= self.time_cap {
            self.aborted = true;
            return None;
        }
        let cb = self.get_game(cur_sp).legal_action_bits(self.reg);
        if cb == 0 {
            return None;
        }
        let is_opp = chooser != self.observer;
        let mut local_hit_depth = false;
        let mut scan = cb;
        while scan != 0 {
            let c_idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if self.nodes_left == 0 || Instant::now() >= self.time_cap {
                self.aborted = true;
                return None;
            }
            let Some(ca) = Action::from_index(c_idx, true) else {
                if is_opp {
                    self.hit_depth_limit |= local_hit_depth;
                    return None;
                }
                continue;
            };
            self.nodes_left -= 1;
            let next_sp = self.clone_into_next(cur_sp);
            self.scratch[next_sp].step_rl(self.reg, ca);
            let (np0, np1, nrng, is_term, winner, waiting) = {
                let b = &self.scratch[next_sp];
                (
                    b.state.players[0].pile.len(),
                    b.state.players[1].pile.len(),
                    b.state.rng,
                    b.state.is_terminal(),
                    b.state.winner,
                    b.state.waiting,
                )
            };
            if np0 != p0_pile || np1 != p1_pile {
                if is_opp {
                    self.hit_depth_limit |= local_hit_depth;
                    return None;
                }
                continue;
            }
            if is_term {
                let win_ok = winner == self.observer
                    && (nrng == rng_before
                        || verify_rng_invariant_1ply_win(
                            self.reg,
                            self.get_game(cur_sp),
                            ca,
                            0,
                            self.observer,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        ));
                if is_opp && !win_ok {
                    self.hit_depth_limit |= local_hit_depth;
                    return None;
                }
                if !is_opp && win_ok {
                    return Some((c_idx, 0));
                }
                continue;
            }
            if nrng != rng_before {
                if is_opp {
                    self.hit_depth_limit |= local_hit_depth;
                    return None;
                }
                continue;
            }
            let wins = if let WaitingV2::ChooseActive { who, .. } = waiting {
                self.hit_depth_limit = false;
                let w = self
                    .solve_choose_active_best(
                        Some(next_sp),
                        who,
                        rem_depth,
                        prompt_depth + 1,
                        p0_pile,
                        p1_pile,
                        rng_before,
                    )
                    .is_some();
                local_hit_depth |= self.hit_depth_limit;
                w
            } else if is_supported_lethal_select_waiting(&self.scratch[next_sp], self.observer) {
                self.hit_depth_limit = false;
                let w = self
                    .solve_select_choice_best(
                        Some(next_sp),
                        rem_depth,
                        prompt_depth + 1,
                        p0_pile,
                        p1_pile,
                        rng_before,
                    )
                    .is_some();
                local_hit_depth |= self.hit_depth_limit;
                w
            } else if matches!(waiting, WaitingV2::Action { who } if who == self.observer) {
                if rem_depth == 0 {
                    local_hit_depth = true;
                    false
                } else {
                    self.hit_depth_limit = false;
                    let w = self
                        .solve_action(Some(next_sp), rem_depth, false, None)
                        .is_some();
                    local_hit_depth |= self.hit_depth_limit;
                    w
                }
            } else {
                false
            };
            if is_opp && !wins {
                self.hit_depth_limit |= local_hit_depth;
                return None;
            }
            if !is_opp && wins {
                return Some((c_idx, 0));
            }
        }
        self.hit_depth_limit |= local_hit_depth;
        if is_opp { Some((usize::MAX, 0)) } else { None }
    }

    /// Resolve a deterministic observer `WaitingV2::SelectCard` / `WaitingV2::SelectOption`
    /// prompt (zero-RNG, zero-draw, matching `stack.pending_request`, `∃` over legal choices).
    fn solve_select_choice_best(
        &mut self,
        cur_sp: Option<usize>,
        rem_depth: usize,
        prompt_depth: u8,
        p0_pile: usize,
        p1_pile: usize,
        rng_before: RngV2,
    ) -> Option<(usize, u8)> {
        if prompt_depth >= 4 {
            return None;
        }
        if !is_supported_lethal_select_waiting(self.get_game(cur_sp), self.observer) {
            return None;
        }
        if self.nodes_left == 0 || Instant::now() >= self.time_cap {
            self.aborted = true;
            return None;
        }
        let cb = self.get_game(cur_sp).legal_action_bits(self.reg);
        if cb == 0 {
            return None;
        }
        let mut local_hit_depth = false;
        let mut scan = cb;
        while scan != 0 {
            let c_idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if self.nodes_left == 0 || Instant::now() >= self.time_cap {
                self.aborted = true;
                return None;
            }
            let Some(ca) = Action::from_index(c_idx, false) else {
                continue;
            };
            self.nodes_left -= 1;
            let next_sp = self.clone_into_next(cur_sp);
            self.scratch[next_sp].step_rl(self.reg, ca);
            let (np0, np1, nrng, is_term, winner, waiting) = {
                let b = &self.scratch[next_sp];
                (
                    b.state.players[0].pile.len(),
                    b.state.players[1].pile.len(),
                    b.state.rng,
                    b.state.is_terminal(),
                    b.state.winner,
                    b.state.waiting,
                )
            };
            if np0 != p0_pile || np1 != p1_pile {
                continue;
            }
            if is_term {
                let win_ok = winner == self.observer
                    && (nrng == rng_before
                        || verify_rng_invariant_1ply_win(
                            self.reg,
                            self.get_game(cur_sp),
                            ca,
                            0,
                            self.observer,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        ));
                if win_ok {
                    return Some((c_idx, 0));
                }
                continue;
            }
            if nrng != rng_before {
                continue;
            }
            let wins = if let WaitingV2::ChooseActive { who, .. } = waiting {
                self.hit_depth_limit = false;
                let w = self
                    .solve_choose_active_best(
                        Some(next_sp),
                        who,
                        rem_depth,
                        prompt_depth + 1,
                        p0_pile,
                        p1_pile,
                        rng_before,
                    )
                    .is_some();
                local_hit_depth |= self.hit_depth_limit;
                w
            } else if is_supported_lethal_select_waiting(&self.scratch[next_sp], self.observer) {
                self.hit_depth_limit = false;
                let w = self
                    .solve_select_choice_best(
                        Some(next_sp),
                        rem_depth,
                        prompt_depth + 1,
                        p0_pile,
                        p1_pile,
                        rng_before,
                    )
                    .is_some();
                local_hit_depth |= self.hit_depth_limit;
                w
            } else if matches!(waiting, WaitingV2::Action { who } if who == self.observer) {
                if rem_depth == 0 {
                    local_hit_depth = true;
                    false
                } else {
                    self.hit_depth_limit = false;
                    let w = self
                        .solve_action(Some(next_sp), rem_depth, false, None)
                        .is_some();
                    local_hit_depth |= self.hit_depth_limit;
                    w
                }
            } else {
                false
            };
            if wins {
                return Some((c_idx, 0));
            }
        }
        self.hit_depth_limit |= local_hit_depth;
        None
    }

    fn solve_action(
        &mut self,
        cur_sp: Option<usize>,
        rem_depth: usize,
        is_root: bool,
        prev_pure_tune: Option<(DefIdx, u16)>,
    ) -> Option<(usize, u8)> {
        if rem_depth == 0 {
            self.hit_depth_limit = true;
            return None;
        }
        if self.nodes_left == 0 || Instant::now() >= self.time_cap {
            self.aborted = true;
            return None;
        }
        let state_hash = if !is_root {
            let h = hash_lethal_state(self.reg, &self.get_game(cur_sp).state, self.observer);
            if let Some(&failed_d) = self.failed_depth.get(&h)
                && (rem_depth as u8) <= failed_d
            {
                if failed_d < u8::MAX {
                    self.hit_depth_limit = true;
                }
                return None;
            }
            if let Some((pd, pu)) = prev_pure_tune {
                let ph = mix_por_tt_key(h, pd, pu);
                if let Some(&failed_d) = self.failed_depth.get(&ph)
                    && (rem_depth as u8) <= failed_d
                {
                    if failed_d < u8::MAX {
                        self.hit_depth_limit = true;
                    }
                    return None;
                }
            }
            h
        } else {
            0
        };

        let me = (self.observer & 1) as usize;
        let opp = me ^ 1;
        let (
            opp_declared_end,
            bits,
            p0_pile,
            p1_pile,
            rng_before,
            is_choose,
            board_has_tune_listener,
            hand_order_live,
            has_multi_target,
        ) = {
            let cur = self.get_game(cur_sp);
            (
                cur.state.players[opp].declared_end,
                if is_root {
                    self.root_bits
                } else {
                    cur.legal_action_bits(self.reg)
                },
                cur.state.players[0].pile.len(),
                cur.state.players[1].pile.len(),
                cur.state.rng,
                cur.state.waiting.is_choose_active(),
                has_tune_side_effect_listener(self.reg, &cur.state, self.observer),
                has_visible_hand_order_effect(self.reg, &cur.state, self.observer, false),
                cur.has_multi_rl_target_action(self.reg, self.observer),
            )
        };

        // Per-action tuple: (action_idx, sub_target, sort_key, pure_tune_card_opt)
        type LethalActEntry = (usize, u8, (u8, u16, u16), Option<(DefIdx, u16)>);
        let mut acts: [LethalActEntry; MAX_SEMANTIC_EDGES] =
            [(0, 0, (0, 0, 0), None); MAX_SEMANTIC_EDGES];
        let mut n_acts = 0usize;
        // Deduplicate identical unattached hand-card defs at the same node (contiguous run only when `hand_order_live`).
        let mut seen_unatt: [(u8, u8, DefIdx, bool, bool, u8, [i32; 4]); ACTION_SPACE_SIZE] =
            [(0, 0, 0, false, false, 0, [0; 4]); ACTION_SPACE_SIZE];
        let mut n_seen_unatt = 0usize;
        // Collect tune candidates sorted by `(def_idx, uid)` BEFORE `seen_fodder` deduplication so
        // every fodder class always selects its minimum `(def_idx, uid)` representative, keeping
        // consecutive pure-tune POR (`>= prev`) 100% monotone and sound.
        let mut tune_cands: [(usize, DefIdx, u16, usize); MAX_HANDS] = [(0, 0, 0, 0); MAX_HANDS];
        let mut n_tune_cands = 0usize;
        let mut seen_fodder: [(u8, u128, u8, bool); MAX_HANDS] = [(0, 0, 0, false); MAX_HANDS];
        let mut n_seen_fodder = 0usize;
        let mut por_pruned = false;
        let mut local_hit_depth_limit = false;

        {
            let p_me = &self.get_game(cur_sp).state.players[me];
            let mut scan = bits;
            while scan != 0 {
                let idx = scan.trailing_zeros() as usize;
                scan &= scan - 1;
                // Only consider DeclareEnd when opponent already declared end (deterministic end-phase summon kills).
                if idx == IDX_DECLARE_END && !opp_declared_end {
                    continue;
                }
                if (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&idx) {
                    let hi = idx - IDX_TUNE_BASE;
                    if let Some(hc) = p_me.hands.as_slice().get(hi)
                        && n_tune_cands < MAX_HANDS
                    {
                        tune_cands[n_tune_cands] = (idx, hc.def_idx, hc.uid.0, hi);
                        n_tune_cands += 1;
                    }
                    continue;
                }
                let prio = lethal_dfs_priority(idx);
                let mut sort_key = (prio, 0u16, idx as u16);

                if (IDX_PLAY_BASE..IDX_TUNE_BASE).contains(&idx) {
                    let rel = idx - IDX_PLAY_BASE;
                    let hi = rel / PLAY_TARGETS_PER_CARD;
                    let tslot = (rel % PLAY_TARGETS_PER_CARD) as u8;
                    if let Some(hc) = p_me.hands.as_slice().get(hi) {
                        if SemanticMoveKey::hand_card_att_sig(p_me, hc.uid) == 0 {
                            let run_occ = if hand_order_live {
                                SemanticMoveKey::hand_card_run_occ(p_me, hi)
                            } else {
                                0
                            };
                            let sig = (
                                0u8,
                                tslot,
                                hc.def_idx,
                                hc.not_initial,
                                hc.is_revealed,
                                run_occ,
                                hc.vars,
                            );
                            if seen_unatt[..n_seen_unatt].contains(&sig) {
                                continue;
                            }
                            if n_seen_unatt < ACTION_SPACE_SIZE {
                                seen_unatt[n_seen_unatt] = sig;
                                n_seen_unatt += 1;
                            }
                        }
                        let ed = &self.reg.entities[usize::from(hc.def_idx)];
                        // Order targeted friendly buffs toward full-energy / active characters first
                        // (`MY_CHARS` play targets use 1-based `tslot = 1..=3` for `characters[0..3]`;
                        // pure move-ordering heuristic with 0% effect on soundness).
                        let t_prio = if ed.target_bank
                            == retaim_core::v2::defs::target_bank::MY_CHARS
                            && let Some(char_slot) = tslot.checked_sub(1)
                            && let Some(ch) = p_me.characters.get(usize::from(char_slot))
                        {
                            let (disp_en, disp_max) =
                                retaim_core::encoder::char_disp_energy(self.reg, ch);
                            let not_full = u16::from(disp_en < disp_max);
                            let not_active = u16::from(ch.uid != p_me.active_char_uid);
                            let inv_e = 15u16.saturating_sub(disp_en.clamp(0, 15) as u16);
                            (not_full << 5) | (not_active << 4) | inv_e
                        } else {
                            0u16
                        };
                        sort_key = (prio, t_prio, idx as u16);
                    }
                }

                if has_multi_target
                    && ((IDX_SKILL_BASE..IDX_TUNE_BASE).contains(&idx) || idx == IDX_TECHNIQUE)
                {
                    let mut subs = [0u8; 4];
                    let n_subs = self.get_game(cur_sp).legal_sub_targets_for_rl_action(
                        self.reg,
                        self.observer,
                        idx,
                        &mut subs,
                    );
                    if n_subs >= 1 {
                        for &st in &subs[..n_subs] {
                            if n_acts < MAX_SEMANTIC_EDGES {
                                acts[n_acts] = (idx, st, sort_key, None);
                                n_acts += 1;
                            }
                        }
                        continue;
                    }
                }
                if n_acts < MAX_SEMANTIC_EDGES {
                    acts[n_acts] = (idx, 0, sort_key, None);
                    n_acts += 1;
                }
            }

            tune_cands[..n_tune_cands].sort_unstable_by_key(|&(_, d, u, _)| (d, u));
            for &(idx, def_idx, uid_raw, hi) in &tune_cands[..n_tune_cands] {
                let hc = &p_me.hands.as_slice()[hi];
                let prio = lethal_dfs_priority(idx);
                let sort_key = (prio, def_idx, uid_raw);
                let mut pure_tune_meta: Option<(DefIdx, u16)> = None;
                let is_pure_tune =
                    !board_has_tune_listener && is_pure_tune_card(self.reg, p_me, hc);
                if is_pure_tune {
                    // Pure elemental tuning cannot win in 1 ply (no damage or triggers).
                    if rem_depth == 1 {
                        local_hit_depth_limit = true;
                        continue;
                    }
                    // Dynamic POR: canonical non-decreasing `(def_idx, uid)` across
                    // consecutive pure tuning steps eliminates k! tune permutations.
                    if let Some((prev_def, prev_uid)) = prev_pure_tune
                        && (def_idx, uid_raw) < (prev_def, prev_uid)
                    {
                        por_pruned = true;
                        continue;
                    }
                }
                // Deduplicate unattached identical tune copies AFTER `rem_depth == 1` and
                // consecutive pure-tune POR guards so POR-pruned lower-UID copies never poison
                // `seen_unatt` for eligible higher-UID copies.
                if SemanticMoveKey::hand_card_att_sig(p_me, hc.uid) == 0 {
                    let run_occ = if hand_order_live {
                        SemanticMoveKey::hand_card_run_occ(p_me, hi)
                    } else {
                        0
                    };
                    let sig = (
                        1u8,
                        0u8,
                        hc.def_idx,
                        hc.not_initial,
                        hc.is_revealed,
                        run_occ,
                        hc.vars,
                    );
                    if seen_unatt[..n_seen_unatt].contains(&sig) {
                        continue;
                    }
                    if n_seen_unatt < ACTION_SPACE_SIZE {
                        seen_unatt[n_seen_unatt] = sig;
                        n_seen_unatt += 1;
                    }
                }
                if is_pure_tune {
                    // Permanently unplayable pure-tune fodder of identical `(kind, non-weapon tags, cost, not_initial)`
                    // is 100% interchangeable when no hand-order-sensitive effect is visible; since `tune_cands`
                    // is sorted by `(def_idx, uid)`, the first seen card in each class is always the minimum `(def_idx, uid)`.
                    if !hand_order_live
                        && let Some(fkey) = perm_fodder_fudge_key(self.reg, p_me, hc)
                    {
                        if seen_fodder[..n_seen_fodder].contains(&fkey) {
                            continue;
                        }
                        if n_seen_fodder < MAX_HANDS {
                            seen_fodder[n_seen_fodder] = fkey;
                            n_seen_fodder += 1;
                        }
                    }
                    pure_tune_meta = Some((def_idx, uid_raw));
                }
                if n_acts < MAX_SEMANTIC_EDGES {
                    acts[n_acts] = (idx, 0, sort_key, pure_tune_meta);
                    n_acts += 1;
                }
            }
        }
        acts[..n_acts].sort_unstable_by_key(|&(_, st, sk, _)| (sk, st));

        let aborted_before = self.aborted;
        let depth_hit_before = self.hit_depth_limit;
        let mut sub_aborted = false;
        let mut sub_hit_depth_limit = local_hit_depth_limit;

        for &(idx, sub_target, _, pure_tune_meta) in &acts[..n_acts] {
            if self.nodes_left == 0 || Instant::now() >= self.time_cap {
                self.aborted = true;
                return None;
            }
            let Some(act) = Action::from_index(idx, is_choose) else {
                continue;
            };
            self.nodes_left -= 1;
            let next_sp = self.clone_into_next(cur_sp);
            let _ = self.scratch[next_sp].step_rl_sub(self.reg, act, sub_target);
            let (np0, np1, nrng, is_term, winner, waiting) = {
                let n = &self.scratch[next_sp];
                (
                    n.state.players[0].pile.len(),
                    n.state.players[1].pile.len(),
                    n.state.rng,
                    n.state.is_terminal(),
                    n.state.winner,
                    n.state.waiting,
                )
            };
            if np0 != p0_pile || np1 != p1_pile {
                continue;
            }
            if is_term {
                if winner == self.observer
                    && (nrng == rng_before
                        || verify_rng_invariant_1ply_win(
                            self.reg,
                            self.get_game(cur_sp),
                            act,
                            sub_target,
                            self.observer,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        ))
                {
                    self.aborted = aborted_before;
                    self.hit_depth_limit = depth_hit_before;
                    return Some((idx, sub_target));
                }
                continue;
            }
            if nrng != rng_before {
                continue;
            }
            let next_pure_tune = if let Some(pt) = pure_tune_meta
                && is_pure_tune_transition(
                    &self.get_game(cur_sp).state,
                    &self.scratch[next_sp].state,
                    self.observer,
                ) {
                Some(pt)
            } else {
                None
            };
            let wins = match waiting {
                WaitingV2::ChooseActive { who, .. } => {
                    self.aborted = false;
                    self.hit_depth_limit = false;
                    let w = self
                        .solve_choose_active_best(
                            Some(next_sp),
                            who,
                            rem_depth - 1,
                            0,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        )
                        .is_some();
                    sub_aborted |= self.aborted;
                    sub_hit_depth_limit |= self.hit_depth_limit;
                    w
                }
                WaitingV2::SelectCard { .. } | WaitingV2::SelectOption { .. }
                    if is_supported_lethal_select_waiting(
                        &self.scratch[next_sp],
                        self.observer,
                    ) =>
                {
                    self.aborted = false;
                    self.hit_depth_limit = false;
                    let w = self
                        .solve_select_choice_best(
                            Some(next_sp),
                            rem_depth - 1,
                            0,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        )
                        .is_some();
                    sub_aborted |= self.aborted;
                    sub_hit_depth_limit |= self.hit_depth_limit;
                    w
                }
                WaitingV2::Action { who } if who == self.observer => {
                    if rem_depth > 1 {
                        self.aborted = false;
                        self.hit_depth_limit = false;
                        let w = self
                            .solve_action(Some(next_sp), rem_depth - 1, false, next_pure_tune)
                            .is_some();
                        sub_aborted |= self.aborted;
                        sub_hit_depth_limit |= self.hit_depth_limit;
                        w
                    } else {
                        sub_hit_depth_limit = true;
                        false
                    }
                }
                _ => false,
            };
            if wins {
                self.aborted = aborted_before;
                self.hit_depth_limit = depth_hit_before;
                return Some((idx, sub_target));
            }
        }

        self.aborted = aborted_before || sub_aborted;
        self.hit_depth_limit = depth_hit_before || sub_hit_depth_limit;
        if !is_root && !sub_aborted {
            // Conflict-driven proof-depth memoization: if no branch hit the depth cap,
            // this state is proven dead at ALL depths (`u8::MAX`).
            let proven_depth = if !sub_hit_depth_limit {
                u8::MAX
            } else {
                rem_depth.min(u8::MAX as usize) as u8
            };
            let store_key = if por_pruned {
                if let Some((pd, pu)) = prev_pure_tune {
                    mix_por_tt_key(state_hash, pd, pu)
                } else {
                    state_hash
                }
            } else {
                state_hash
            };
            let entry = self.failed_depth.entry(store_key).or_insert(0);
            *entry = (*entry).max(proven_depth);
        }
        None
    }
}

/// Build a strictly public-belief-derived expected dice pool summing to `total_dice`
/// without ever reading raw hidden opponent dice lanes.
/// Subtracts `pinned_counts` (`0=Omni, 1..=7=Cryo..=Dendro`) from `root_belief[..8] * 4.0`
/// (`0..=6=Cryo..=Dendro, 7=Omni`) so already-pinned lanes are never double-counted.
#[cfg_attr(not(test), allow(dead_code))]
fn expected_dice_from_belief(
    total_dice: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    pinned_counts: [u8; 8],
) -> DicePoolV2 {
    if total_dice == 0 {
        return DicePoolV2::EMPTY;
    }
    let mut raw_weights = [0.0f32; 8];
    let mut weights = [0.0f32; 8];
    let mut raw_sum = 0.0f32;
    let mut w_sum = 0.0f32;
    for (i, &raw) in root_belief[..8].iter().enumerate() {
        let base = if raw.is_finite() {
            raw.clamp(0.0, 4.0) * 4.0
        } else {
            0.0
        };
        let pinned_lane = if i == 7 { 0 } else { i + 1 };
        let residual = (base - f32::from(pinned_counts[pinned_lane])).max(0.0);
        raw_weights[i] = base;
        raw_sum += base;
        weights[i] = residual;
        w_sum += residual;
    }
    if w_sum <= 1e-6 {
        if raw_sum <= 1e-6 {
            return DicePoolV2::EMPTY;
        }
        weights = raw_weights;
        w_sum = raw_sum;
    }
    let total_f = f32::from(total_dice);
    let mut counts = [0u8; 8];
    let mut fracs = [(0.0f32, 0usize); 8];
    let mut assigned = 0u8;
    for i in 0..8 {
        let exact = (weights[i] / w_sum) * total_f;
        let base = exact.floor().clamp(0.0, total_f) as u8;
        counts[i] = base;
        assigned = assigned.saturating_add(base);
        fracs[i] = (exact - f32::from(base), i);
    }
    if assigned < total_dice {
        fracs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let rem = usize::from(total_dice - assigned);
        for &(_, idx) in fracs.iter().take(rem) {
            counts[idx] = counts[idx].saturating_add(1);
        }
    }
    let mut pool = DicePoolV2::EMPTY;
    for (i, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let dk = if i == 7 {
            DiceKind::OmniOrAligned
        } else {
            DiceKind::from_u8((i + 1) as u8)
        };
        pool.add(dk, cnt);
    }
    pool
}

/// Zero-MCTS tactical wrapper around a raw policy distribution (`log_probs`) with optional
/// public `OppDeckEvidence`: runs exact Lethal DFS first (preserving `sub_target`), then
/// `def_guard` over the top-4 policy candidates before falling back to raw argmax.
pub fn choose_raw_tactical_action_with_sub_ev(
    reg: &RegistryV2,
    game: &GameV2,
    actor: u8,
    mask_bits: u128,
    log_probs: &[f32],
    opp_evidence: Option<&OppDeckEvidence>,
) -> (usize, u8, bool) {
    if mask_bits == 0 {
        return (IDX_DECLARE_END, 0, false);
    }
    if mask_bits.count_ones() <= 1 && !game.has_multi_rl_target_action(reg, actor) {
        return (mask_bits.trailing_zeros() as usize, 0, false);
    }
    if let Some((lethal_idx, lethal_sub)) = iterative_deepening_lethal_dfs_bounded_sub(
        reg,
        game,
        actor,
        mask_bits,
        None,
        LETHAL_DFS_MAX_DEPTH,
        LETHAL_DFS_MAX_NODES,
        LETHAL_DFS_TIME_CAP_MS,
    ) {
        return (lethal_idx, lethal_sub, true);
    }
    let mut ranked: Vec<(usize, f32)> = Vec::new();
    let mut b = mask_bits;
    while b != 0 {
        let idx = b.trailing_zeros() as usize;
        b &= b - 1;
        if idx < ACTION_SPACE_SIZE {
            let lp = log_probs.get(idx).copied().unwrap_or(f32::NEG_INFINITY);
            ranked.push((idx, lp));
        }
    }
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if ranked.is_empty() {
        return (IDX_DECLARE_END, 0, false);
    }
    let top_idx = ranked[0].0;
    if matches!(game.state.waiting, WaitingV2::Action { who } if who == actor) && ranked.len() > 1 {
        let top4: Vec<(usize, usize)> = ranked.iter().take(4).map(|&(i, _)| (i, 0)).collect();
        let zero_belief = [0.0f32; PRIVILEGED_DIM];
        let (verdicts, _, _) = find_defensive_opp_lethal_candidates_tracked(
            reg,
            game,
            actor,
            &zero_belief,
            &top4,
            None,
            opp_evidence,
        );
        if verdicts.first() == Some(&DefGuardVerdict::OppLethal)
            && let Some(safe_pos) = verdicts
                .iter()
                .position(|&v| v != DefGuardVerdict::OppLethal)
        {
            return (top4[safe_pos].0, 0, true);
        }
    }
    (top_idx, 0, false)
}

/// Zero-MCTS tactical wrapper around a raw policy distribution (`log_probs`):
/// delegates to [`choose_raw_tactical_action_with_sub_ev`] with `opp_evidence = None`.
pub fn choose_raw_tactical_action_with_sub(
    reg: &RegistryV2,
    game: &GameV2,
    actor: u8,
    mask_bits: u128,
    log_probs: &[f32],
) -> (usize, u8, bool) {
    choose_raw_tactical_action_with_sub_ev(reg, game, actor, mask_bits, log_probs, None)
}

/// Zero-MCTS tactical wrapper around a raw policy distribution (`log_probs`):
/// delegates to [`choose_raw_tactical_action_with_sub`] and drops `sub_target`.
pub fn choose_raw_tactical_action(
    reg: &RegistryV2,
    game: &GameV2,
    actor: u8,
    mask_bits: u128,
    log_probs: &[f32],
) -> (usize, bool) {
    let (a, _, used) = choose_raw_tactical_action_with_sub(reg, game, actor, mask_bits, log_probs);
    (a, used)
}

/// Bounded iterative-deepening lethal DFS (`depth 1..=9`, Dynamic POR + CDCL proof-depth TT, max 1024 nodes, hard 10 ms cap).
/// Supports `ElementalTuning`/`Switch` reachability, `DeclareEnd` end-phase summon kills when
/// `opp.declared_end == true`, and universal quantification (`∀` alive opponent standbys) on
/// `WaitingV2::ChooseActive`. Zero RNG/draw/hidden-info peeking.
#[cfg_attr(not(test), allow(dead_code))]
fn iterative_deepening_lethal_dfs(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_bits: u128,
    deadline: Option<Instant>,
) -> Option<usize> {
    iterative_deepening_lethal_dfs_bounded(
        reg,
        game,
        observer,
        root_bits,
        deadline,
        LETHAL_DFS_MAX_DEPTH,
        LETHAL_DFS_MAX_NODES,
        LETHAL_DFS_TIME_CAP_MS,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn iterative_deepening_lethal_dfs_bounded(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_bits: u128,
    deadline: Option<Instant>,
    max_depth: usize,
    max_nodes: usize,
    time_cap_ms: u64,
) -> Option<usize> {
    iterative_deepening_lethal_dfs_bounded_sub(
        reg,
        game,
        observer,
        root_bits,
        deadline,
        max_depth,
        max_nodes,
        time_cap_ms,
    )
    .map(|(a, _)| a)
}

#[inline]
fn is_supported_lethal_select_waiting(game: &GameV2, observer: u8) -> bool {
    match (game.state.waiting, game.stack.pending_request) {
        (
            WaitingV2::SelectCard { who, count, .. },
            Some(PendingRequestCtx::SelectCard { who: req_who, .. }),
        ) => who == observer && req_who == who && count > 0,
        (
            WaitingV2::SelectOption { who, count },
            Some(PendingRequestCtx::SelectOption { who: req_who, .. }),
        ) => who == observer && req_who == who && count > 0,
        _ => false,
    }
}

#[inline]
fn is_supported_lethal_death_switch(game: &GameV2, observer: u8) -> bool {
    matches!(
        game.state.waiting,
        WaitingV2::ChooseActive { who, is_init: false } if who == observer
    ) && matches!(
        game.stack.top_frame(),
        Some(retaim_core::v2::events::ContFrame::PostSkillDefeated {
            saved_flags,
            pending_mask,
            ..
        }) if *saved_flags != 0xFF && (*pending_mask & (1u8 << (observer & 1))) != 0
    )
}

#[inline]
fn is_supported_lethal_root(game: &GameV2, observer: u8) -> bool {
    matches!(game.state.waiting, WaitingV2::Action { who } if who == observer)
        || is_supported_lethal_death_switch(game, observer)
        || is_supported_lethal_select_waiting(game, observer)
}

#[allow(clippy::too_many_arguments)]
pub fn iterative_deepening_lethal_dfs_bounded_sub(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_bits: u128,
    deadline: Option<Instant>,
    max_depth: usize,
    max_nodes: usize,
    time_cap_ms: u64,
) -> Option<(usize, u8)> {
    if !is_supported_lethal_root(game, observer) {
        return None;
    }
    let mut time_cap = Instant::now() + Duration::from_millis(time_cap_ms);
    if let Some(d) = deadline
        && d < time_cap
    {
        time_cap = d;
    }
    if Instant::now() >= time_cap {
        return None;
    }

    let p0_pile = game.state.players[0].pile.len();
    let p1_pile = game.state.players[1].pile.len();
    let rng_before = game.state.rng;
    let is_action_root = matches!(game.state.waiting, WaitingV2::Action { who } if who == observer);
    let is_death_switch_root = matches!(
        game.state.waiting,
        WaitingV2::ChooseActive { who, is_init: false } if who == observer
    );

    let mut ctx = LethalSolverCtx {
        reg,
        root_game: game,
        observer,
        root_bits,
        nodes_left: max_nodes,
        time_cap,
        aborted: false,
        hit_depth_limit: false,
        failed_depth: HashMap::with_capacity(max_nodes.min(512)),
        scratch: Vec::with_capacity((max_depth * 2 + 2).min(24)),
    };
    // Keep shortest-first 1, 2, 3 plies, then stride by 3 (`6, 9`) for deep searches so
    // low-branching POR subtrees reach depth 7..9 cleanly within the 1024-node / 10 ms budget.
    let mut depth = 1usize;
    while depth <= max_depth {
        ctx.aborted = false;
        ctx.hit_depth_limit = false;
        let res = if is_action_root {
            ctx.solve_action(None, depth, true, None)
        } else if is_death_switch_root {
            ctx.solve_choose_active_best(None, observer, depth, 0, p0_pile, p1_pile, rng_before)
        } else {
            ctx.solve_select_choice_best(None, depth, 0, p0_pile, p1_pile, rng_before)
        };
        if let Some(pair) = res {
            return Some(pair);
        }
        if !ctx.hit_depth_limit
            || ctx.aborted
            || ctx.nodes_left == 0
            || Instant::now() >= ctx.time_cap
        {
            break;
        }
        if depth == max_depth {
            break;
        }
        depth = if depth < 3 {
            depth + 1
        } else {
            (depth + 3).min(max_depth)
        };
    }
    None
}

/// Public wrapper returning `(proven_depth, pv_actions)` for a deterministic forced-lethal line
/// strictly from `game` (zero hidden-info peeking, zero RNG/draw assumptions).
pub fn find_forced_lethal_line(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    max_depth: usize,
    max_nodes: usize,
    time_cap_ms: u64,
) -> Option<(usize, Vec<usize>)> {
    find_forced_lethal_line_with_sub(reg, game, observer, max_depth, max_nodes, time_cap_ms)
        .map(|(d, pv)| (d, pv.into_iter().map(|(a, _)| a).collect()))
}

/// Sub-target-preserving variant of [`find_forced_lethal_line`] returning `(proven_depth, Vec<(action_idx, sub_target)>)`.
pub fn find_forced_lethal_line_with_sub(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    max_depth: usize,
    max_nodes: usize,
    time_cap_ms: u64,
) -> Option<(usize, Vec<(usize, u8)>)> {
    if max_depth == 0 || time_cap_ms == 0 {
        return None;
    }
    if !is_supported_lethal_root(game, observer) {
        return None;
    }
    let root_bits = game.legal_action_bits(reg);
    if root_bits == 0 {
        return None;
    }
    let shared_deadline = Instant::now() + Duration::from_millis(time_cap_ms);
    let cap = max_depth.min(LETHAL_DFS_MAX_DEPTH);
    let mut proven_depth = None;
    let mut first_action = None;
    for d in 1..=cap {
        if Instant::now() >= shared_deadline {
            break;
        }
        if let Some(pair) = iterative_deepening_lethal_dfs_bounded_sub(
            reg,
            game,
            observer,
            root_bits,
            Some(shared_deadline),
            d,
            max_nodes,
            time_cap_ms,
        ) {
            proven_depth = Some(d);
            first_action = Some(pair);
            break;
        }
    }
    let d_found = proven_depth?;
    let mut pv = Vec::with_capacity(d_found);
    let mut cur = *game;
    let (mut cur_act, mut cur_sub) = first_action?;
    let mut rem_depth = d_found;
    while pv.len() < 16 {
        let was_action = matches!(cur.state.waiting, WaitingV2::Action { who } if who == observer);
        pv.push((cur_act, cur_sub));
        let action = Action::from_index(cur_act, cur.state.waiting.is_choose_active())?;
        let _ = cur.step_rl_sub(reg, action, cur_sub);
        if cur.state.winner == observer {
            break;
        }
        if was_action {
            rem_depth = rem_depth.saturating_sub(1);
        }
        if Instant::now() >= shared_deadline || !is_supported_lethal_root(&cur, observer) {
            break;
        }
        let is_trailing_prompt = !matches!(cur.state.waiting, WaitingV2::Action { .. });
        if rem_depth == 0 && !is_trailing_prompt {
            break;
        }
        let next_bits = cur.legal_action_bits(reg);
        if next_bits == 0 {
            break;
        }
        let next_res = if rem_depth == 0 {
            // Trailing non-Action prompt triggered by the final Action: only check immediate
            // zero-extra-Action winning continuations (`rem_depth == 0`).
            let p0_pile = cur.state.players[0].pile.len();
            let p1_pile = cur.state.players[1].pile.len();
            let rng_before = cur.state.rng;
            let mut ctx = LethalSolverCtx {
                reg,
                root_game: &cur,
                observer,
                root_bits: next_bits,
                nodes_left: max_nodes,
                time_cap: shared_deadline,
                aborted: false,
                hit_depth_limit: false,
                failed_depth: HashMap::new(),
                scratch: Vec::with_capacity(8),
            };
            if is_supported_lethal_death_switch(&cur, observer) {
                ctx.solve_choose_active_best(None, observer, 0, 0, p0_pile, p1_pile, rng_before)
            } else {
                ctx.solve_select_choice_best(None, 0, 0, p0_pile, p1_pile, rng_before)
            }
        } else {
            iterative_deepening_lethal_dfs_bounded_sub(
                reg,
                &cur,
                observer,
                next_bits,
                Some(shared_deadline),
                rem_depth,
                max_nodes,
                time_cap_ms,
            )
        };
        match next_res {
            Some((next_act, next_sub)) => {
                cur_act = next_act;
                cur_sub = next_sub;
            }
            None => break,
        }
    }
    Some((d_found, pv))
}

/// Defensive 3-ply public-board opponent-lethal guard (zero hidden-info peeking).
/// Active only in danger/endgame (`my_alive_chars == 1 || my_total_hp <= 12`).
/// For each candidate action handing the turn to `opp` (or resolving End Phase on `DeclareEnd`),
/// checks with known unambiguous opponent hand cards (empty when unknown) and pinned `min_known_dice`
/// plus belief-expected remaining dice (capped at `depth=3, 160 nodes, 1.5ms/cand, 12ms cap`)
/// whether the move walks into deterministic opponent board lethal.
/// Returns a bit-aligned `Vec<bool>` of lethal candidates (never empties all candidates in caller).
#[cfg(test)]
fn find_defensive_opp_lethal_candidates(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    candidates: &[(usize, usize)],
    deadline: Option<Instant>,
) -> Vec<bool> {
    find_defensive_opp_lethal_candidates_with_evidence(
        reg,
        game,
        observer,
        root_belief,
        candidates,
        deadline,
        None,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UncheckedReason {
    DangerGateInactive,
    TimedOut,
    InvalidAction,
    ChooseActiveFollowup,
    OtherWaiting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DefGuardVerdict {
    VerifiedSafe,
    OppLethal,
    FastAction,
    Unchecked(UncheckedReason),
}

#[cfg(test)]
fn find_defensive_opp_lethal_candidates_with_evidence(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    candidates: &[(usize, usize)],
    deadline: Option<Instant>,
    opp_evidence: Option<&OppDeckEvidence>,
) -> Vec<bool> {
    find_defensive_opp_lethal_candidates_tracked(
        reg,
        game,
        observer,
        root_belief,
        candidates,
        deadline,
        opp_evidence,
    )
    .0
    .into_iter()
    .map(|v| v == DefGuardVerdict::OppLethal)
    .collect()
}

fn find_defensive_opp_lethal_candidates_tracked(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    candidates: &[(usize, usize)],
    deadline: Option<Instant>,
    opp_evidence: Option<&OppDeckEvidence>,
) -> (Vec<DefGuardVerdict>, u8, u8) {
    find_defensive_opp_lethal_candidates_tracked_sub(
        reg,
        game,
        observer,
        root_belief,
        candidates,
        None,
        deadline,
        opp_evidence,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_defensive_opp_lethal_candidates_tracked_sub(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    _root_belief: &[f32; PRIVILEGED_DIM],
    candidates: &[(usize, usize)],
    cand_sub_targets: Option<&[u8]>,
    deadline: Option<Instant>,
    opp_evidence: Option<&OppDeckEvidence>,
) -> (Vec<DefGuardVerdict>, u8, u8) {
    let mut verdicts =
        vec![DefGuardVerdict::Unchecked(UncheckedReason::DangerGateInactive); candidates.len()];
    if !matches!(game.state.waiting, WaitingV2::Action { who } if who == observer) {
        return (verdicts, 0, 0);
    }
    let my_p = &game.state.players[(observer & 1) as usize];
    let my_alive_chars = my_p
        .characters
        .iter()
        .filter(|c| c.alive && c.hp > 0)
        .count();
    let my_total_hp: i32 = my_p
        .characters
        .iter()
        .filter(|c| c.alive)
        .map(|c| c.hp.max(0))
        .sum();
    if my_alive_chars != 1 && my_total_hp > 12 {
        return (verdicts, 0, 0);
    }
    let mut guard_cap = Instant::now() + Duration::from_millis(DEFENSIVE_LETHAL_TIME_CAP_MS);
    if let Some(d) = deadline
        && d < guard_cap
    {
        guard_cap = d;
    }
    if Instant::now() >= guard_cap {
        verdicts.fill(DefGuardVerdict::Unchecked(UncheckedReason::TimedOut));
        return (verdicts, 0, candidates.len().min(u8::MAX as usize) as u8);
    }

    let opp = observer ^ 1;
    let mut checked = 0u8;
    let mut timed_out = 0u8;
    let mut probe = *game;
    for (ci, &(action_idx, _)) in candidates.iter().enumerate() {
        let now = Instant::now();
        if now >= guard_cap {
            verdicts[ci..].fill(DefGuardVerdict::Unchecked(UncheckedReason::TimedOut));
            timed_out = timed_out
                .saturating_add(candidates.len().saturating_sub(ci).min(u8::MAX as usize) as u8);
            break;
        }
        let cand_cap = (now + Duration::from_micros(DEFENSIVE_LETHAL_PER_CAND_US)).min(guard_cap);
        checked = checked.saturating_add(1);
        game.clone_into(&mut probe);
        // Strip hidden opponent hand/pile/initial_pile_defs and replace dice faces with
        // STRICTLY confirmed `min_known_dice` ONLY (zero hallucinated belief dice in hard-veto!).
        // Retain publicly revealed or unambiguous known opponent hand slots IN-PLACE (keeping
        // `hc.uid` so hand attachments like `IneffectiveWhenPlayed`/`CostIncrease` stay bound),
        // resetting `vars` on every retained card (zero Arena private-var leak) and pruning
        // orphaned attachments.
        let opp_dice_total = probe.state.players[opp as usize].dice.total();
        let orig_hand_len = probe.state.players[opp as usize].hands.len();
        let mut slot_map: [Option<(DefIdx, bool)>; MAX_HANDS] = [None; MAX_HANDS];
        let mut extra_known: [Option<(DefIdx, bool)>; MAX_HANDS] = [None; MAX_HANDS];
        let mut n_extra_known = 0usize;
        if let Some(ev) = opp_evidence {
            for &(slot_idx, ref ids, is_non_initial) in &ev.known_hand_slots {
                if ids.len() == 1
                    && let Some(didx) = reg.find_entity(ids[0])
                {
                    if slot_idx < orig_hand_len && slot_idx < MAX_HANDS {
                        slot_map[slot_idx] = Some((didx, is_non_initial));
                    } else if n_extra_known < MAX_HANDS {
                        extra_known[n_extra_known] = Some((didx, is_non_initial));
                        n_extra_known += 1;
                    }
                }
            }
        }
        let mut kept_hand: retaim_core::fixed_vec::FixedVec<CardInst, MAX_HANDS> =
            retaim_core::fixed_vec::FixedVec::new();
        for (si, hc) in probe.state.players[opp as usize]
            .hands
            .as_slice()
            .iter()
            .copied()
            .enumerate()
        {
            if let Some((didx, is_ni)) = slot_map.get(si).copied().flatten() {
                // Overwrite placeholder `fallback_card` while keeping `hc.uid` for attachments.
                let mut retained = hc;
                retained.def_idx = didx;
                retained.not_initial = is_ni;
                retained.uninit_vars = false;
                retained.vars = retaim_core::v2::primitives::compute_inserted_vars(
                    reg.entities[usize::from(didx)].var_configs,
                    None,
                    &[],
                    false,
                );
                kept_hand.push(retained);
            } else if hc.is_revealed {
                let mut retained = hc;
                retained.uninit_vars = false;
                retained.vars = retaim_core::v2::primitives::compute_inserted_vars(
                    reg.entities[usize::from(hc.def_idx)].var_configs,
                    None,
                    &[],
                    false,
                );
                kept_hand.push(retained);
            }
        }
        probe.state.players[opp as usize].hands.clear();
        for &hc in kept_hand.as_slice() {
            if probe.state.players[opp as usize].hands.len() < MAX_HANDS {
                probe.state.players[opp as usize].hands.push(hc);
            }
        }
        for (didx, is_non_initial) in extra_known[..n_extra_known].iter().copied().flatten() {
            if probe.state.players[opp as usize].hands.len() < MAX_HANDS {
                let uid = probe.state.alloc_uid();
                probe.state.players[opp as usize].hands.push(CardInst {
                    uid,
                    def_idx: didx,
                    not_initial: is_non_initial,
                    uninit_vars: false,
                    vars: retaim_core::v2::primitives::compute_inserted_vars(
                        reg.entities[usize::from(didx)].var_configs,
                        None,
                        &[],
                        false,
                    ),
                    ..CardInst::default()
                });
            }
        }
        {
            let p_opp = &mut probe.state.players[opp as usize];
            p_opp
                .attachments
                .retain(|a| p_opp.hands.iter().any(|hc| hc.uid == a.host_uid));
            p_opp.pile.clear();
            p_opp.initial_pile_defs.clear();
        }
        let (pinned_counts, _pinned_total) = resolve_pinned_dice(
            opp_evidence.map_or([0u8; 8], |ev| ev.min_known_dice),
            opp_dice_total,
        );
        let mut opp_dice = DicePoolV2::EMPTY;
        for (lane, &cnt) in pinned_counts.iter().enumerate() {
            if cnt > 0 {
                opp_dice.add(dice_kind_for_lane(lane), cnt);
            }
        }
        probe.state.players[opp as usize].dice = opp_dice;
        probe.state.players[opp as usize].invalidate_listen();

        let Some(act) = Action::from_index(action_idx, false) else {
            verdicts[ci] = DefGuardVerdict::Unchecked(UncheckedReason::InvalidAction);
            continue;
        };
        let sub_target = cand_sub_targets
            .and_then(|s| s.get(ci).copied())
            .unwrap_or(0);
        probe.step_rl_sub(reg, act, sub_target);
        if probe.state.is_terminal() {
            verdicts[ci] = if probe.state.winner == opp {
                DefGuardVerdict::OppLethal
            } else {
                DefGuardVerdict::VerifiedSafe
            };
            continue;
        }
        verdicts[ci] = match probe.state.waiting {
            WaitingV2::Action { who } if who == observer => DefGuardVerdict::FastAction,
            WaitingV2::Action { who } if who == opp => {
                let opp_bits = probe.legal_action_bits(reg);
                if opp_bits == 0 {
                    DefGuardVerdict::VerifiedSafe
                } else if iterative_deepening_lethal_dfs_bounded(
                    reg,
                    &probe,
                    opp,
                    opp_bits,
                    Some(cand_cap),
                    DEFENSIVE_LETHAL_MAX_DEPTH,
                    DEFENSIVE_LETHAL_MAX_NODES,
                    DEFENSIVE_LETHAL_TIME_CAP_MS,
                )
                .is_some()
                {
                    DefGuardVerdict::OppLethal
                } else if Instant::now() >= cand_cap {
                    timed_out = timed_out.saturating_add(1);
                    DefGuardVerdict::Unchecked(UncheckedReason::TimedOut)
                } else {
                    DefGuardVerdict::VerifiedSafe
                }
            }
            WaitingV2::ChooseActive { .. } => {
                DefGuardVerdict::Unchecked(UncheckedReason::ChooseActiveFollowup)
            }
            _ => DefGuardVerdict::Unchecked(UncheckedReason::OtherWaiting),
        };
    }
    (verdicts, checked, timed_out)
}

/// Maximum number of root search candidates reported in `SearchDecision`.
pub const MAX_REPORTED_CANDIDATES: usize = 5;

/// Maximum principal-variation (PV) continuation depth stored per candidate.
pub const MAX_PV_LEN: usize = 5;

/// Summary telemetry for one root candidate action explored by SO-ISMCTS.
#[derive(Clone, Copy, Debug, Default)]
pub struct SearchCandidate {
    pub action_idx: usize,
    pub sub_target: u8,
    pub visits: u32,
    pub q: f32,
    pub prior: f32,
    pub pv_actors: [u8; MAX_PV_LEN],
    pub pv_actions: [u8; MAX_PV_LEN],
    pub pv_is_same_round_action: [bool; MAX_PV_LEN],
    pub pv_len: u8,
}

fn extract_pv(
    tree: &SoTree,
    root_edge_idx: usize,
    root_round: u16,
    root_action_idx: usize,
) -> ([u8; MAX_PV_LEN], [u8; MAX_PV_LEN], [bool; MAX_PV_LEN], u8) {
    let mut actors = [0u8; MAX_PV_LEN];
    let mut actions = [0u8; MAX_PV_LEN];
    let mut is_same_round_action = [false; MAX_PV_LEN];
    let mut seen = [0i32; MAX_PV_LEN];
    let mut same_round_open = root_action_idx != IDX_DECLARE_END;
    let mut len = 0usize;
    let mut node_i = tree.best_child_for_pv(root_edge_idx);
    while len < MAX_PV_LEN && node_i >= 0 {
        if node_i == 0 || seen[..len].contains(&node_i) {
            break;
        }
        seen[len] = node_i;
        let node = &tree.nodes[node_i as usize];
        if !node.expanded || node.round != root_round {
            break;
        }
        let mut best_edge: Option<(usize, &SoEdge)> = None;
        let mut best_q = f32::NEG_INFINITY;
        let mut ei = node.first_edge;
        while ei >= 0 {
            let e_idx = ei as usize;
            let e = &tree.edges[e_idx];
            if e.visits > 0 {
                let q = e.value_sum / (e.visits as f32);
                let better = match best_edge {
                    None => true,
                    Some((_, cur)) => {
                        e.visits > cur.visits
                            || (e.visits == cur.visits && q.total_cmp(&best_q).is_gt())
                    }
                };
                if better {
                    best_edge = Some((e_idx, e));
                    best_q = q;
                }
            }
            ei = e.next_edge;
        }
        let Some((be_idx, be)) = best_edge else {
            break;
        };
        actors[len] = node.actor;
        actions[len] = be.action_idx;
        if same_round_open && node.is_action_prompt {
            is_same_round_action[len] = true;
        }
        if be.action_idx as usize == IDX_DECLARE_END {
            same_round_open = false;
        }
        len += 1;
        node_i = tree.best_child_for_pv(be_idx);
    }
    (actors, actions, is_same_round_action, len as u8)
}

/// Zero-alloc diagnostic telemetry captured per `belief_puct_search_detailed` call.
#[derive(Clone, Copy, Debug)]
pub struct SearchStats {
    pub stop_reason: &'static str,
    pub gpu_ms: u32,
    pub cache_hits: u32,
    pub batch_dedup_hits: u32,
    pub gpu_evals: u32,
    pub padded_evals: u32,
    pub terminal_hits: u32,
    pub skipped_inflight: u32,
    pub max_depth: u16,
    pub leaf_depth_sum: u32,
    pub opp_unseen_appended: u32,
    pub obs_unseen_appended: u64,
    pub opp_unseen_visits: u32,
    pub opp_unseen_picks: u32,
    pub root_top1_p: f32,
    pub root_entropy: f32,
    pub chosen_prior_rank: u16,
    pub chosen_rel_lp: f32,
    pub def_vetoed_cnt: u16,
    pub ood_penalized_cnt: u16,
    pub world_v_mean: f32,
    pub world_q_std: f32,
    pub bel_act_plus_omni: f32,
    pub bel_omni: f32,
    pub bel_dice_ent: f32,
    pub opp_seen_n: u16,
    pub opp_hidden_rem: u16,
    pub opp_unseen_budget: u16,
    pub opp_n_tmpls: u16,
    pub opp_fallback_used: bool,
    pub opp_pair_fallback_used: bool,
    pub opp_post_cands: u16,
    pub def_guard_checked: u8,
    pub def_guard_timed_out: u8,
    pub carryover_hit: bool,
    pub intra_pid_tt_probes: u32,
    pub intra_pid_tt_hits: u32,
    pub na_st_mpc_fired: u32,
    pub obs_dag_merges: u32,
}

impl Default for SearchStats {
    fn default() -> Self {
        Self {
            stop_reason: "none",
            gpu_ms: 0,
            cache_hits: 0,
            batch_dedup_hits: 0,
            gpu_evals: 0,
            padded_evals: 0,
            terminal_hits: 0,
            skipped_inflight: 0,
            max_depth: 0,
            leaf_depth_sum: 0,
            opp_unseen_appended: 0,
            obs_unseen_appended: 0,
            opp_unseen_visits: 0,
            opp_unseen_picks: 0,
            root_top1_p: 0.0,
            root_entropy: 0.0,
            chosen_prior_rank: 0,
            chosen_rel_lp: 0.0,
            def_vetoed_cnt: 0,
            ood_penalized_cnt: 0,
            world_v_mean: 0.0,
            world_q_std: 0.0,
            bel_act_plus_omni: 0.0,
            bel_omni: 0.0,
            bel_dice_ent: 0.0,
            opp_seen_n: 0,
            opp_hidden_rem: 0,
            opp_unseen_budget: 0,
            opp_n_tmpls: 0,
            opp_fallback_used: false,
            opp_pair_fallback_used: false,
            opp_post_cands: 0,
            def_guard_checked: 0,
            def_guard_timed_out: 0,
            carryover_hit: false,
            intra_pid_tt_probes: 0,
            intra_pid_tt_hits: 0,
            na_st_mpc_fired: 0,
            obs_dag_merges: 0,
        }
    }
}

/// Detailed decision metadata returned by `belief_puct_search_detailed`.
#[derive(Clone, Copy, Debug)]
pub struct SearchDecision {
    pub action_idx: usize,
    pub sub_target: u8,
    pub root_v_pub: f32,
    pub best_q: f32,
    pub sims_used: usize,
    pub unique_evals: usize,
    pub used_lethal: bool,
    pub top_candidates: [SearchCandidate; MAX_REPORTED_CANDIDATES],
    pub top_len: usize,
    pub stats: SearchStats,
}

/// Blind deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search using any
/// [`SearchEvaluator`], forcing `blind_opp_deck = true` and accepting server `root_mask_bits`
/// plus public `OppDeckEvidence`.
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_blind_detailed_with_eval<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    mut cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
) -> SearchDecision {
    cfg.blind_opp_deck = true;
    belief_puct_search_detailed_masked_with_evidence_eval_cache(
        reg,
        game,
        eval,
        cfg,
        seed,
        deadline,
        root_mask_bits,
        evidence,
        None,
    )
}

/// Blind search variant reusing a match-scoped bounded [`MatchEvalCache`] (no `particles` reuse).
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_blind_detailed_with_eval_cache<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
    cache: Option<&mut MatchEvalCache>,
) -> SearchDecision {
    belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        game,
        eval,
        cfg,
        seed,
        deadline,
        root_mask_bits,
        evidence,
        cache,
        None,
    )
}

/// Blind search variant reusing both a stateless [`MatchEvalCache`] and particle-only
/// [`SearchCarryover`] across fast-action chains (never reuses stale public state or `SoTree`).
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_blind_detailed_with_eval_cache_and_carryover<
    E: SearchEvaluator + ?Sized,
>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    mut cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
    cache: Option<&mut MatchEvalCache>,
    carryover: Option<&mut SearchCarryover>,
) -> SearchDecision {
    cfg.blind_opp_deck = true;
    belief_puct_search_core(
        reg,
        game,
        eval,
        cfg,
        seed,
        deadline,
        root_mask_bits,
        evidence,
        cache,
        carryover,
        None,
    )
    .0
}

/// Generic core of Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS parameterized over any
/// [`SearchEvaluator`] (direct model reference or centralized inference client).
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_detailed_masked_with_evidence_eval<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
) -> SearchDecision {
    belief_puct_search_detailed_masked_with_evidence_eval_cache(
        reg,
        game,
        eval,
        cfg,
        seed,
        deadline,
        root_mask_bits,
        evidence,
        None,
    )
}

/// Training target bundle emitted by blind `SoTree` Expert Iteration search.
#[derive(Clone, Debug)]
pub struct SearchExitTarget {
    pub decision: SearchDecision,
    pub pi_exit: [f32; ACTION_SPACE_SIZE],
    pub v_mix: f32,
    pub policy_valid: bool,
}

fn masked_softmax_bits(
    logits: &[f32; ACTION_SPACE_SIZE],
    mask_bits: u128,
) -> [f32; ACTION_SPACE_SIZE] {
    let mut out = [0.0f32; ACTION_SPACE_SIZE];
    let mut max_l = f32::NEG_INFINITY;
    let mut scan = mask_bits;
    let mut legal_cnt = 0usize;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        legal_cnt += 1;
        if logits[a].is_finite() && logits[a] > max_l {
            max_l = logits[a];
        }
    }
    if legal_cnt == 0 {
        return out;
    }
    if !max_l.is_finite() {
        let u = 1.0 / (legal_cnt as f32);
        let mut s = mask_bits;
        while s != 0 {
            let a = s.trailing_zeros() as usize;
            s &= s - 1;
            out[a] = u;
        }
        return out;
    }
    let mut sum_e = 0.0f32;
    let mut s = mask_bits;
    while s != 0 {
        let a = s.trailing_zeros() as usize;
        s &= s - 1;
        if logits[a].is_finite() {
            let e = (logits[a] - max_l).exp();
            out[a] = e;
            sum_e += e;
        }
    }
    if sum_e > 0.0 && sum_e.is_finite() {
        let inv = 1.0 / sum_e;
        let mut s2 = mask_bits;
        while s2 != 0 {
            let a = s2.trailing_zeros() as usize;
            s2 &= s2 - 1;
            out[a] *= inv;
        }
    } else {
        let u = 1.0 / (legal_cnt as f32);
        let mut s2 = mask_bits;
        while s2 != 0 {
            let a = s2.trailing_zeros() as usize;
            s2 &= s2 - 1;
            out[a] = u;
        }
    }
    out
}

fn forced_lethal_pi_exit(
    lethal_idx: usize,
    root_bits: u128,
    legal_count: usize,
) -> [f32; ACTION_SPACE_SIZE] {
    let mut out = [0.0f32; ACTION_SPACE_SIZE];
    if legal_count <= 1 {
        out[lethal_idx] = 1.0;
        return out;
    }
    out[lethal_idx] = 0.95;
    let rem = 0.05 / ((legal_count - 1) as f32);
    let mut s = root_bits;
    while s != 0 {
        let a = s.trailing_zeros() as usize;
        s &= s - 1;
        if a != lethal_idx {
            out[a] = rem;
        }
    }
    out
}

/// Blind ExIt search helper: forces `blind_opp_deck = true` and `evidence = None`
/// (strictly public board/history extraction, zero hidden-info peeking).
pub fn belief_puct_search_blind_exit_with_eval_cache<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    mut cfg: BeliefSearchConfig,
    seed: u32,
    c_scale: f32,
    external_cache: Option<&mut MatchEvalCache>,
) -> SearchExitTarget {
    cfg.blind_opp_deck = true;
    let (decision, target_opt) = belief_puct_search_core(
        reg,
        game,
        eval,
        cfg,
        seed,
        None,
        None,
        None,
        external_cache,
        None,
        Some(c_scale),
    );
    target_opt.unwrap_or(SearchExitTarget {
        v_mix: decision.root_v_pub,
        pi_exit: [0.0; ACTION_SPACE_SIZE],
        policy_valid: false,
        decision,
    })
}

/// Generic core of Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS accepting an optional
/// match-scoped bounded [`MatchEvalCache`].
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_detailed_masked_with_evidence_eval_cache<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
    external_cache: Option<&mut MatchEvalCache>,
) -> SearchDecision {
    belief_puct_search_core(
        reg,
        game,
        eval,
        cfg,
        seed,
        deadline,
        root_mask_bits,
        evidence,
        external_cache,
        None,
        None,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn belief_puct_search_core<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    game: &GameV2,
    eval: &E,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
    external_cache: Option<&mut MatchEvalCache>,
    external_carryover: Option<&mut SearchCarryover>,
    exit_c_scale: Option<f32>,
) -> (SearchDecision, Option<SearchExitTarget>) {
    let deadline = deadline.or_else(|| {
        cfg.deadline_ms
            .filter(|&ms| ms > 0)
            .map(|ms| Instant::now() + Duration::from_millis(ms))
    });
    let raw_root_bits = game.legal_action_bits(reg);
    let mut root_bits = raw_root_bits;
    if let Some(mb) = root_mask_bits {
        let inter = root_bits & mb;
        if inter == 0 {
            let decision = SearchDecision {
                action_idx: IDX_DECLARE_END,
                sub_target: 0,
                root_v_pub: 0.0,
                best_q: 0.0,
                sims_used: 0,
                unique_evals: 0,
                used_lethal: false,
                top_candidates: [SearchCandidate::default(); MAX_REPORTED_CANDIDATES],
                top_len: 0,
                stats: SearchStats {
                    stop_reason: "single_cand",
                    ..SearchStats::default()
                },
            };
            let exit = exit_c_scale.map(|_| SearchExitTarget {
                decision,
                pi_exit: [0.0; ACTION_SPACE_SIZE],
                v_mix: 0.0,
                policy_valid: false,
            });
            return (decision, exit);
        }
        root_bits = inter;
    }
    let legal_count = root_bits.count_ones() as usize;
    if legal_count == 0 {
        let decision = SearchDecision {
            action_idx: IDX_DECLARE_END,
            sub_target: 0,
            root_v_pub: 0.0,
            best_q: 0.0,
            sims_used: 0,
            unique_evals: 0,
            used_lethal: false,
            top_candidates: [SearchCandidate::default(); MAX_REPORTED_CANDIDATES],
            top_len: 0,
            stats: SearchStats {
                stop_reason: "single_cand",
                ..SearchStats::default()
            },
        };
        let exit = exit_c_scale.map(|_| SearchExitTarget {
            decision,
            pi_exit: [0.0; ACTION_SPACE_SIZE],
            v_mix: 0.0,
            policy_valid: false,
        });
        return (decision, exit);
    }
    let first_legal = root_bits.trailing_zeros() as usize;
    let first_actor = game.state.current_actor().unwrap_or(0);
    let mut first_subs = [0u8; 4];
    let first_n_subs =
        game.legal_sub_targets_for_rl_action(reg, first_actor, first_legal, &mut first_subs);
    if legal_count == 1 && first_n_subs <= 1 {
        let first_sub = if first_n_subs == 1 { first_subs[0] } else { 0 };
        let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
        top_candidates[0] = SearchCandidate {
            action_idx: first_legal,
            sub_target: first_sub,
            visits: 0,
            q: 0.0,
            prior: 1.0,
            ..SearchCandidate::default()
        };
        let decision = SearchDecision {
            action_idx: first_legal,
            sub_target: first_sub,
            root_v_pub: 0.0,
            best_q: 0.0,
            sims_used: 0,
            unique_evals: 0,
            used_lethal: false,
            top_candidates,
            top_len: 1,
            stats: SearchStats {
                stop_reason: "single_cand",
                ..SearchStats::default()
            },
        };
        let exit = exit_c_scale.map(|_| {
            let mut pi_exit = [0.0f32; ACTION_SPACE_SIZE];
            pi_exit[first_legal] = 1.0;
            SearchExitTarget {
                decision,
                pi_exit,
                v_mix: 0.0,
                policy_valid: false,
            }
        });
        return (decision, exit);
    }

    let observer = game.state.current_actor().unwrap_or(0);
    let root_kind = RootKind::from_waiting(game.state.waiting);
    // 1. Bounded iterative-deepening lethal DFS (`depth 1..=9`, Dynamic POR + CDCL proof-depth TT, max 1024 nodes, hard 10 ms cap)
    //    covering Tune/Switch reachability, DeclareEnd summon kills (when opp declared end), and ∀ ChooseActive.
    let lethal_depth = cfg.max_lethal_depth.min(LETHAL_DFS_MAX_DEPTH);
    if root_kind.allows_lethal_dfs()
        && lethal_depth > 0
        && let Some((lethal_idx, lethal_sub)) = iterative_deepening_lethal_dfs_bounded_sub(
            reg,
            game,
            observer,
            root_bits,
            deadline,
            lethal_depth,
            LETHAL_DFS_MAX_NODES,
            LETHAL_DFS_TIME_CAP_MS,
        )
    {
        let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
        top_candidates[0] = SearchCandidate {
            action_idx: lethal_idx,
            sub_target: lethal_sub,
            visits: 0,
            q: 1.0,
            prior: 1.0,
            ..SearchCandidate::default()
        };
        let decision = SearchDecision {
            action_idx: lethal_idx,
            sub_target: lethal_sub,
            root_v_pub: 1.0,
            best_q: 1.0,
            sims_used: 0,
            unique_evals: 0,
            used_lethal: true,
            top_candidates,
            top_len: 1,
            stats: SearchStats {
                stop_reason: "lethal",
                ..SearchStats::default()
            },
        };
        let exit = exit_c_scale.map(|_| SearchExitTarget {
            decision,
            pi_exit: forced_lethal_pi_exit(lethal_idx, root_bits, legal_count),
            v_mix: 1.0,
            policy_valid: legal_count >= 2,
        });
        return (decision, exit);
    }

    let is_stochastic_root = root_kind.is_stochastic_root();
    let k_particles = cfg.num_worlds.clamp(1, MAX_PARTICLES);
    let mut rng = MinStdRng::new(seed.max(1));

    // Check particle-only carryover BEFORE building `OppLegalCardPool` so hits skip the
    // posterior + MPS forward-backward sweep completely.
    let carry_eligible = cfg.particle_carryover
        && root_kind.allows_particle_carryover()
        && game.state.phase == PhaseKind::Action;
    let carry_fp = carry_eligible.then(|| {
        compute_carryover_fingerprint(
            reg,
            game,
            observer,
            k_particles,
            cfg.blind_opp_deck,
            evidence,
        )
    });
    let (carried_particles, carried_opp_stats) = match (carry_fp, external_carryover.as_deref()) {
        (Some(fp), Some(co)) => {
            let cp = try_transplant_carryover(reg, game, observer, fp, co, &mut rng);
            let st = cp.as_ref().map(|_| co.opp_stats);
            (cp, st)
        }
        _ => (None, None),
    };

    // Build opponent rules-legal card pool ONCE per root decision on carryover miss when `blind_opp_deck`.
    let mut opp_pool = (cfg.blind_opp_deck && carried_particles.is_none()).then(|| {
        OppLegalCardPool::build_with_options(
            reg,
            game,
            observer,
            evidence,
            cfg.opp_burst_tilt,
            cfg.opp_tech_floor,
            cfg.weight_opp_templates,
            cfg.mps_prior_weight,
            cfg.mps_prior_path.as_deref(),
            cfg.adaptive_mps_weight,
            cfg.forensic_lr,
        )
    });
    let mut stats = SearchStats {
        stop_reason: "budget",
        ..SearchStats::default()
    };
    if let Some(ref pool) = opp_pool {
        stats.opp_seen_n = pool.opp_seen_n;
        stats.opp_hidden_rem = pool.opp_hidden_rem;
        stats.opp_unseen_budget = pool.unseen_budget.min(u16::MAX as usize) as u16;
        stats.opp_n_tmpls = pool.opp_n_tmpls;
        stats.opp_fallback_used = pool.opp_fallback_used;
        stats.opp_pair_fallback_used = pool.opp_pair_fallback_used;
        stats.opp_post_cands = pool.opp_post_cands;
    } else if let Some(cs) = carried_opp_stats {
        stats.opp_seen_n = cs.opp_seen_n;
        stats.opp_hidden_rem = cs.opp_hidden_rem;
        stats.opp_unseen_budget = cs.opp_unseen_budget;
        stats.opp_n_tmpls = cs.opp_n_tmpls;
        stats.opp_fallback_used = cs.opp_fallback_used;
        stats.opp_pair_fallback_used = cs.opp_pair_fallback_used;
        stats.opp_post_cands = cs.opp_post_cands;
    }

    let raw_budget = (cfg.num_worlds.max(1) * cfg.sims_per_world.max(1)).max(2);
    let mut total_budget = root_kind.budget_cap(raw_budget);
    let _search_room_guard = eval.enter_search_scope();
    let probe_voi_rooms = if cfg.probe_voi {
        eval.active_rooms().max(1)
    } else {
        1
    };

    let mut tmp_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tmp_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut tmp_eq = [0i32; CHAR_EQUIP_SLOTS];
    let mut tmp_mask = [0.0f32; ACTION_SPACE_SIZE];

    // 2. Single Root Evaluation via `forward_search_with_belief`:
    //    obtains prior logits, zero-covariate-shift `V_pub`, AND opponent belief `[64]` in 1 pass!
    let mut local_cache_storage: MatchEvalCache;
    let eval_cache: &mut MatchEvalCache = if let Some(ext) = external_cache {
        ext
    } else {
        local_cache_storage = MatchEvalCache::with_capacity(total_budget + 16);
        &mut local_cache_storage
    };
    let is_v10 = eval.schema_version() == 10;
    let priv_dim = if is_v10 {
        V10_PRIVILEGED_DIM
    } else {
        PRIVILEGED_DIM
    };
    let encode_actor = |g: &GameV2,
                        bits: u128,
                        obs: &mut [f32; ACTOR_OBS_DIM],
                        tok: &mut [i32; NUM_ENTITY_TOKENS],
                        eq: &mut [i32; CHAR_EQUIP_SLOTS],
                        mask: &mut [f32; ACTION_SPACE_SIZE]|
     -> u128 {
        if is_v10 {
            encode_actor_f32_mask_with_bits_v10(reg, g, bits, obs, tok, eq, mask)
        } else {
            encode_actor_f32_mask_with_bits(reg, g, bits, obs, tok, eq, mask)
        }
    };
    let mut rpc_unique_evals: usize = 0;
    let mut root_lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    let raw_root_lp: [f32; ACTION_SPACE_SIZE];
    let mut root_belief = [0.0f32; PRIVILEGED_DIM];
    let root_v_pub: f32;
    let root_obs_hash: u64;
    {
        let r_bits = encode_actor(
            game,
            raw_root_bits,
            &mut tmp_obs,
            &mut tmp_tok,
            &mut tmp_eq,
            &mut tmp_mask,
        );
        let mut tmp_md = [0i32; MY_DECK_SLOTS];
        encode_my_deck_ids(game, &mut tmp_md);
        let r_hash = hash_mix_my_deck(
            hash_public_obs(&tmp_obs, &tmp_tok, &tmp_eq, r_bits),
            &tmp_md,
        );
        root_obs_hash = r_hash;
        let t_gpu0 = Instant::now();
        let pvec =
            eval.eval_root_with_belief_deck(&tmp_obs, &tmp_tok, &tmp_eq, Some(&tmp_md), &tmp_mask);
        stats.gpu_ms = stats
            .gpu_ms
            .saturating_add(t_gpu0.elapsed().as_millis().min(u32::MAX as u128) as u32);
        stats.gpu_evals = stats.gpu_evals.saturating_add(1);
        root_lp.copy_from_slice(&pvec[..ACTION_SPACE_SIZE]);
        raw_root_lp = root_lp;
        root_v_pub = if pvec[ACTION_SPACE_SIZE].is_finite() {
            pvec[ACTION_SPACE_SIZE].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        root_belief.copy_from_slice(&pvec[ACTION_SPACE_SIZE + 1..ROOT_BELIEF_STRIDE]);
        // Summarize opponent dice belief (strictly from `root_belief[..8]`).
        let opp_p = &game.state.players[((observer & 1) ^ 1) as usize];
        let act_elem = opp_p
            .active_slot()
            .and_then(|s| opp_p.characters.get(s))
            .and_then(|c| reg.characters.get(usize::from(c.def_idx)))
            .map_or(0usize, |cd| tag_bit::element_from_tags(cd.tags) as usize);
        let mut b_sum = 0.0f32;
        let mut b_vals = [0.0f32; 8];
        for (bi, &raw) in root_belief[..8].iter().enumerate() {
            let v = if raw.is_finite() {
                raw.clamp(0.0, 4.0) * 4.0
            } else {
                0.0
            };
            b_vals[bi] = v;
            b_sum += v;
        }
        stats.bel_omni = b_vals[7];
        stats.bel_act_plus_omni = if (1..=7).contains(&act_elem) {
            b_vals[act_elem - 1] + b_vals[7]
        } else {
            b_vals[7]
        };
        if b_sum > 1e-6 {
            let mut ent = 0.0f32;
            for &v in &b_vals {
                let p = v / b_sum;
                if p > 1e-6 {
                    ent -= p * p.ln();
                }
            }
            stats.bel_dice_ent = ent;
        }
        eval_cache.insert(r_hash, (root_lp, root_v_pub));
        rpc_unique_evals += 1;
    }

    // Initialize shared SO-ISMCTS tree & expand root semantically (summing duplicate unattached cards
    // and splitting `MULTI_RL_TARGET` actions by concrete `sub_target`).
    let root_hand_order_live = has_visible_hand_order_effect(reg, &game.state, observer, true);
    let mut tree = SoTree::new(observer, total_budget + 8);
    tree.expand_node_game(0, observer, reg, game, &root_lp, root_bits, root_v_pub);
    // Keep `root_lp` aligned with aggregated log-probs across duplicate semantic groups,
    // and maintain exact per-edge log-probs (`edge_root_lp`) conserving probability mass when
    // a `MULTI_RL_TARGET` action splits into `k` `sub_target` edges (`lp - ln(k)`).
    let mut edge_root_lp: Vec<f32> = vec![f32::NEG_INFINITY; tree.edges.len()];
    {
        let mut ei = tree.nodes[0].first_edge;
        let mut scan_lps = [0.0f32; ACTION_SPACE_SIZE];
        while ei >= 0 {
            let e = &tree.edges[ei as usize];
            let base_key_no_sub = e.key.0 & !(0xFu64 << 32);
            let mut n_lp = 0usize;
            let mut scan = root_bits;
            while scan != 0 {
                let a = scan.trailing_zeros() as usize;
                scan &= scan - 1;
                let ka = semantic_move_key_for_node_sub(
                    reg,
                    &game.state,
                    a,
                    false,
                    root_hand_order_live,
                    0,
                );
                if (ka.0 & !(0xFu64 << 32)) == base_key_no_sub {
                    scan_lps[n_lp] = if root_lp[a].is_finite() {
                        root_lp[a]
                    } else {
                        f32::NEG_INFINITY
                    };
                    n_lp += 1;
                }
            }
            let merged_lp = if n_lp > 1 {
                log_sum_exp(&scan_lps[..n_lp])
            } else if n_lp == 1 {
                scan_lps[0]
            } else {
                root_lp[e.action_idx as usize]
            };
            if e.sub_target == 0 && n_lp > 1 {
                root_lp[e.action_idx as usize] = merged_lp;
            }
            // Count root sibling edges sharing this exact `key` ignoring `sub_target`.
            let mut k_sub = 0u32;
            let mut ej = tree.nodes[0].first_edge;
            while ej >= 0 {
                if (tree.edges[ej as usize].key.0 & !(0xFu64 << 32)) == base_key_no_sub {
                    k_sub += 1;
                }
                ej = tree.edges[ej as usize].next_edge;
            }
            edge_root_lp[ei as usize] = if k_sub > 1 && merged_lp.is_finite() {
                merged_lp - (k_sub as f32).ln()
            } else {
                merged_lp
            };
            ei = e.next_edge;
        }
    }

    // 3. Gumbel Sequential Halving (`g = 0` at test time -> top-m semantic edges by prior logit)
    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(legal_count); // (rep_action_idx, root_edge_idx)
    {
        let mut ei = tree.nodes[0].first_edge;
        while ei >= 0 {
            let e = &tree.edges[ei as usize];
            candidates.push((e.action_idx as usize, ei as usize));
            ei = e.next_edge;
        }
    }
    if matches!(game.state.waiting, WaitingV2::RerollDice { .. }) {
        dedup_reroll_candidates(
            reg,
            game,
            observer,
            &mut root_lp,
            &mut tree,
            &mut candidates,
        );
        edge_root_lp.fill(f32::NEG_INFINITY);
        for &(a, ei) in &candidates {
            edge_root_lp[ei] = root_lp[a];
        }
    } else if matches!(game.state.waiting, WaitingV2::SwitchHands { .. }) {
        dedup_mulligan_candidates(game, observer, &mut root_lp, &mut tree, &mut candidates);
        edge_root_lp.fill(f32::NEG_INFINITY);
        for &(a, ei) in &candidates {
            edge_root_lp[ei] = root_lp[a];
        }
    }
    if candidates.len() == 1 {
        let (only_a, only_ei) = candidates[0];
        let only_sub = tree.edges[only_ei].sub_target;
        let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
        top_candidates[0] = SearchCandidate {
            action_idx: only_a,
            sub_target: only_sub,
            visits: 0,
            q: root_v_pub,
            prior: tree.edges[only_ei].prior,
            ..SearchCandidate::default()
        };
        stats.stop_reason = "single_cand";
        stats.root_top1_p = 1.0;
        let decision = SearchDecision {
            action_idx: only_a,
            sub_target: only_sub,
            root_v_pub,
            best_q: root_v_pub,
            sims_used: 0,
            unique_evals: rpc_unique_evals,
            used_lethal: false,
            top_candidates,
            top_len: 1,
            stats,
        };
        let exit = exit_c_scale.map(|_| SearchExitTarget {
            decision,
            pi_exit: masked_softmax_bits(&raw_root_lp, root_bits),
            v_mix: root_v_pub,
            policy_valid: false,
        });
        return (decision, exit);
    }
    candidates.sort_by(|&(a1, ei1), &(a2, ei2)| {
        let l1 = if edge_root_lp[ei1].is_finite() {
            edge_root_lp[ei1]
        } else {
            f32::NEG_INFINITY
        };
        let l2 = if edge_root_lp[ei2].is_finite() {
            edge_root_lp[ei2]
        } else {
            f32::NEG_INFINITY
        };
        l2.total_cmp(&l1)
            .then_with(|| a1.cmp(&a2))
            .then_with(|| tree.edges[ei1].sub_target.cmp(&tree.edges[ei2].sub_target))
    });

    // Post-root room-throttling (`v11` Track-0 B4): evaluate sharpness over semantically merged &
    // deduplicated `candidates` using normalized `edge_root_lp` (avoids duplicate-card splits and
    // `root_mask_bits` leakage) so trivial moves yield GPU compute to contested `50/50` positions.
    if cfg.probe_voi && probe_voi_rooms > 1 {
        let top1_lp = edge_root_lp[candidates[0].1];
        let top2_lp = candidates
            .get(1)
            .map_or(f32::NEG_INFINITY, |&(_, ei)| edge_root_lp[ei]);
        let sum_exp: f32 = if top1_lp.is_finite() {
            candidates
                .iter()
                .filter(|&&(_, ei)| edge_root_lp[ei].is_finite())
                .map(|&(_, ei)| (edge_root_lp[ei] - top1_lp).exp())
                .sum()
        } else {
            0.0
        };
        let p_max = if sum_exp > 0.0 {
            (1.0 / sum_exp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gap = if top1_lp.is_finite() && top2_lp.is_finite() {
            (top1_lp - top2_lp).max(0.0)
        } else {
            f32::INFINITY
        };
        let contested = p_max < 0.78 && gap < 0.90 && root_v_pub.abs() < 0.75;
        let r = probe_voi_rooms as f32;
        let (scaled, floor) = if contested {
            (
                ((total_budget as f32) / r.powf(0.35)).round() as usize,
                (cfg.max_considered_actions.max(2) * 4).max(192),
            )
        } else {
            (
                ((total_budget as f32) / r).round() as usize,
                (cfg.max_considered_actions.max(2) * 4).max(64),
            )
        };
        total_budget = scaled.max(floor).min(total_budget);
    }
    let prior_floor: f32 = root_kind.prior_floor();
    let skip_ood_tail = !root_kind.allows_ood_tail();
    if is_stochastic_root {
        let max_lp = candidates
            .iter()
            .map(|&(_, ei)| edge_root_lp[ei])
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = candidates
            .iter()
            .filter(|&&(_, ei)| edge_root_lp[ei].is_finite() && max_lp.is_finite())
            .map(|&(_, ei)| (edge_root_lp[ei] - max_lp).exp())
            .sum();
        let min_prob = if root_kind == RootKind::Mulligan {
            0.01
        } else {
            0.025
        };
        let max_m = (if root_kind == RootKind::Mulligan {
            8usize
        } else {
            6usize
        })
        .min(cfg.max_considered_actions.max(2));
        let mut filtered: Vec<(usize, usize)> = Vec::with_capacity(max_m);
        for (i, &(a, ei)) in candidates.iter().enumerate() {
            if filtered.len() >= max_m {
                break;
            }
            if i == 0 {
                filtered.push((a, ei));
                continue;
            }
            let prob = if sum_exp.is_finite()
                && sum_exp > 0.0
                && edge_root_lp[ei].is_finite()
                && max_lp.is_finite()
            {
                (edge_root_lp[ei] - max_lp).exp() / sum_exp
            } else {
                0.0
            };
            if prob >= min_prob {
                filtered.push((a, ei));
            }
        }
        candidates = filtered;
        if candidates.len() == 1 {
            let (only_a, only_ei) = candidates[0];
            let only_sub = tree.edges[only_ei].sub_target;
            let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
            top_candidates[0] = SearchCandidate {
                action_idx: only_a,
                sub_target: only_sub,
                visits: 0,
                q: root_v_pub,
                prior: tree.edges[only_ei].prior,
                ..SearchCandidate::default()
            };
            stats.stop_reason = "single_cand";
            stats.root_top1_p = 1.0;
            let decision = SearchDecision {
                action_idx: only_a,
                sub_target: only_sub,
                root_v_pub,
                best_q: root_v_pub,
                sims_used: 0,
                unique_evals: rpc_unique_evals,
                used_lethal: false,
                top_candidates,
                top_len: 1,
                stats,
            };
            let exit = exit_c_scale.map(|_| SearchExitTarget {
                decision,
                pi_exit: masked_softmax_bits(&raw_root_lp, root_bits),
                v_mix: root_v_pub,
                policy_valid: false,
            });
            return (decision, exit);
        }
    } else if root_kind.allows_nucleus_pruning() {
        // Action-root nucleus pruning: keep top-k covering 99% cumulative prob or p >= 0.005,
        // clamped to [root_min_keep.max(2), max_considered_actions].
        let all_candidates = if cfg.structural_safety_floor {
            Some(candidates.clone())
        } else {
            None
        };
        action_root_nucleus_keep_grouped_edge(
            &mut candidates,
            &edge_root_lp,
            &tree,
            cfg.max_considered_actions,
            cfg.root_min_keep,
        );
        // M1 P0-4 (tightened): bounded pre-search structural safety floor before def_guard / halving.
        // Never exceeds `max_considered_actions`, requires `rel_lp >= -6.0`, and gates SwitchActive
        // on genuine lethal danger (`active_hp <= 4 || my_alive_chars == 1 || my_total_hp <= 12`).
        if let Some(ref all_c) = all_candidates {
            let max_c = cfg.max_considered_actions.max(2);
            let pre_max_lp = candidates
                .iter()
                .map(|&(_, ei)| edge_root_lp[ei])
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            let inject_bounded = |cands: &mut Vec<(usize, usize)>, pair: (usize, usize)| {
                if cands.len() < max_c {
                    cands.push(pair);
                } else if let Some(last) = cands.last_mut()
                    && last.0 != IDX_DECLARE_END
                {
                    *last = pair;
                }
            };
            let me_p = &game.state.players[(observer & 1) as usize];
            let opp_p = &game.state.players[((observer ^ 1) & 1) as usize];
            let active_hp = me_p
                .characters
                .iter()
                .find(|c| c.uid == me_p.active_char_uid && c.alive)
                .map_or(0, |c| c.hp);
            let my_alive_chars = me_p.characters.iter().filter(|c| c.alive).count();
            let my_total_hp: i32 = me_p
                .characters
                .iter()
                .filter(|c| c.alive)
                .map(|c| c.hp)
                .sum();
            if !opp_p.declared_end
                && me_p.dice.total() <= 2
                && let Some(&end_pair) = all_c.iter().find(|&&(a, _)| a == IDX_DECLARE_END)
                && !candidates.iter().any(|&(a, _)| a == IDX_DECLARE_END)
                && edge_root_lp[end_pair.1].is_finite()
                && pre_max_lp.is_finite()
                && (edge_root_lp[end_pair.1] - pre_max_lp) >= -6.0
            {
                inject_bounded(&mut candidates, end_pair);
            }
            if active_hp > 0
                && (active_hp <= 4 || my_alive_chars == 1 || my_total_hp <= 12)
                && !opp_p.declared_end
                && opp_p.dice.total() >= 3
                && let Some(&sw_pair) = all_c
                    .iter()
                    .find(|&&(a, _)| (IDX_SWITCH_BASE..IDX_SKILL_BASE).contains(&a))
                && !candidates.iter().any(|&(a, _)| a == sw_pair.0)
                && edge_root_lp[sw_pair.1].is_finite()
                && pre_max_lp.is_finite()
                && (edge_root_lp[sw_pair.1] - pre_max_lp) >= -6.0
            {
                inject_bounded(&mut candidates, sw_pair);
            }
        }
    } else {
        let m_init = candidates.len().min(cfg.max_considered_actions.max(2));
        candidates.truncate(m_init);
    }

    // Defensive 3-ply public-board opponent-lethal guard (danger/endgame only, 1.5 ms/cand, <= 12 ms).
    // Never hard-deletes all combat actions to leave only unchecked fast actions, and never
    // short-circuits to a 0-sim `def_guard_only` return when the sole survivor is a fast action.
    let n_root_edges = tree.edges.len();
    let mut def_penalized_edges: Vec<bool> = vec![false; n_root_edges];
    if !cfg.disable_def_guard && root_kind.allows_def_guard() && candidates.len() >= 2 {
        let cand_subs: Vec<u8> = candidates
            .iter()
            .map(|&(_, ei)| tree.edges[ei].sub_target)
            .collect();
        let (verdicts, checked, timed_out) = find_defensive_opp_lethal_candidates_tracked_sub(
            reg,
            game,
            observer,
            &root_belief,
            &candidates,
            Some(&cand_subs),
            deadline,
            evidence,
        );
        stats.def_guard_checked = checked;
        stats.def_guard_timed_out = timed_out;
        let lethal_count = verdicts
            .iter()
            .filter(|&&v| v == DefGuardVerdict::OppLethal)
            .count();
        let non_fast_non_lethal_count = verdicts
            .iter()
            .filter(|&&v| !matches!(v, DefGuardVerdict::OppLethal | DefGuardVerdict::FastAction))
            .count();
        if lethal_count > 0 && non_fast_non_lethal_count == 0 {
            // Only unchecked fast actions (or zero actions) appear safe: keep all candidates and
            // apply a soft penalty to flagged lethal edges so SO-ISMCTS actually searches continuations.
            for (i, &(_, ei)) in candidates.iter().enumerate() {
                if verdicts[i] == DefGuardVerdict::OppLethal && ei < def_penalized_edges.len() {
                    def_penalized_edges[ei] = true;
                    stats.def_vetoed_cnt = stats.def_vetoed_cnt.saturating_add(1);
                }
            }
        } else if non_fast_non_lethal_count > 0 && lethal_count > 0 {
            let mut safe = Vec::with_capacity(candidates.len() - lethal_count);
            let mut sole_verdict = DefGuardVerdict::Unchecked(UncheckedReason::DangerGateInactive);
            for (i, &(a, ei)) in candidates.iter().enumerate() {
                if verdicts[i] == DefGuardVerdict::OppLethal {
                    tree.edges[ei].visits = 1;
                    tree.edges[ei].value_sum = -1.0;
                    stats.def_vetoed_cnt = stats.def_vetoed_cnt.saturating_add(1);
                } else {
                    sole_verdict = verdicts[i];
                    safe.push((a, ei));
                }
            }
            candidates = safe;
            if candidates.len() == 1 && sole_verdict == DefGuardVerdict::VerifiedSafe {
                let (only_a, only_ei) = candidates[0];
                let only_sub = tree.edges[only_ei].sub_target;
                let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
                top_candidates[0] = SearchCandidate {
                    action_idx: only_a,
                    sub_target: only_sub,
                    visits: 0,
                    q: root_v_pub,
                    prior: tree.edges[only_ei].prior,
                    ..SearchCandidate::default()
                };
                stats.stop_reason = "def_guard_only";
                let decision = SearchDecision {
                    action_idx: only_a,
                    sub_target: only_sub,
                    root_v_pub,
                    best_q: root_v_pub,
                    sims_used: 0,
                    unique_evals: rpc_unique_evals,
                    used_lethal: false,
                    top_candidates,
                    top_len: 1,
                    stats,
                };
                let exit = exit_c_scale.map(|_| SearchExitTarget {
                    decision,
                    pi_exit: masked_softmax_bits(&raw_root_lp, root_bits),
                    v_mix: root_v_pub,
                    policy_valid: false,
                });
                return (decision, exit);
            }
        }
    }

    // Pre-halving max root log-prob (retained for `ood_tail_penalty` even if top-prior is eliminated).
    let root_max_lp = candidates
        .iter()
        .map(|&(_, ei)| edge_root_lp[ei])
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    // Count ALL distinct root candidates subject to OOD tail penalty (not only post-halving finalists).
    for &(_, ei) in &candidates {
        let root_rel = if edge_root_lp[ei].is_finite() && root_max_lp.is_finite() {
            edge_root_lp[ei] - root_max_lp
        } else {
            -4.0
        };
        if ood_tail_penalty(root_rel, skip_ood_tail, cfg.ood_tail_threshold) < 0.0 {
            stats.ood_penalized_cnt = stats.ood_penalized_cnt.saturating_add(1);
        }
    }

    // Compute root top-1 softmax probability across candidate edges for live early stopping.
    let (top_prior_ei, p_max) = {
        let mut max_lp = f32::NEG_INFINITY;
        let mut best_ei = candidates.first().map_or(0usize, |&(_, ei)| ei);
        for &(_, ei) in &candidates {
            if edge_root_lp[ei].is_finite() && edge_root_lp[ei] > max_lp {
                max_lp = edge_root_lp[ei];
                best_ei = ei;
            }
        }
        let sum_exp: f32 = candidates
            .iter()
            .filter(|&&(_, ei)| edge_root_lp[ei].is_finite() && max_lp.is_finite())
            .map(|&(_, ei)| (edge_root_lp[ei] - max_lp).exp())
            .sum();
        let pm = if sum_exp.is_finite() && sum_exp > 0.0 {
            1.0 / sum_exp
        } else {
            0.0
        };
        let mut r_ent = 0.0f32;
        if sum_exp.is_finite() && sum_exp > 0.0 && max_lp.is_finite() {
            for &(_, ei) in &candidates {
                if edge_root_lp[ei].is_finite() {
                    let p = (edge_root_lp[ei] - max_lp).exp() / sum_exp;
                    if p > 1e-6 {
                        r_ent -= p * p.ln();
                    }
                }
            }
        }
        stats.root_top1_p = pm;
        stats.root_entropy = r_ent;
        (best_ei, pm)
    };
    let mut pq_sum: Vec<f64> = vec![0.0; n_root_edges * k_particles];
    let mut pq_sum2: Vec<f64> = vec![0.0; n_root_edges * k_particles];
    let mut pq_cnt: Vec<u32> = vec![0u32; n_root_edges * k_particles];

    let num_phases = if root_kind == RootKind::InitActives && candidates.len() <= 3 {
        1
    } else {
        (candidates.len() as f32).log2().ceil().max(1.0) as usize
    };

    struct PendingLeaf {
        leaf_node: Option<usize>,
        det_idx: usize,
        leaf_actor: u8,
        root_ei: usize,
        pid: u8,
        path: Vec<(usize, usize)>,
        bits: u128,
        batch_slot: usize,
        is_fast: bool,
    }

    struct ToEncode {
        leaf_node: Option<usize>,
        det_idx: usize,
        leaf_actor: u8,
        root_ei: usize,
        pid: u8,
        bits: u128,
        path: Vec<(usize, usize)>,
    }

    let ood_threshold = if cfg.ood_tail_threshold.is_finite() {
        cfg.ood_tail_threshold
    } else {
        DEFAULT_OOD_TAIL_THRESHOLD
    };
    let use_opp_oracle = cfg.use_opp_oracle_leaf;
    let use_sym_oracle = cfg.use_sym_oracle_leaf;
    let use_any_oracle = use_opp_oracle || use_sym_oracle;
    let use_fast_leaf = !use_any_oracle && eval.has_fast_leaf();
    const FAST_LEAF_HASH_SALT: u64 = 0x517C_C1B7_2722_0A95;

    struct EncodedLeaf {
        obs: [f32; ACTOR_OBS_DIM],
        tok: [i32; NUM_ENTITY_TOKENS],
        eq: [i32; CHAR_EQUIP_SLOTS],
        md: [i32; MY_DECK_SLOTS],
        mask: [f32; ACTION_SPACE_SIZE],
        priv_vec: [f32; V10_PRIVILEGED_DIM],
        is_oracle: bool,
        bits: u128,
        hash: u64,
    }

    let mut tasks: Vec<(usize, u8, u8, u32)> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut to_encode: Vec<ToEncode> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut pending: Vec<PendingLeaf> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_hashes: Vec<u64> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_obs = Vec::with_capacity(MAX_WAVE_LEAVES * ACTOR_OBS_DIM);
    let mut batch_tok = Vec::with_capacity(MAX_WAVE_LEAVES * NUM_ENTITY_TOKENS);
    let mut batch_eq = Vec::with_capacity(MAX_WAVE_LEAVES * CHAR_EQUIP_SLOTS);
    let mut batch_md = Vec::with_capacity(MAX_WAVE_LEAVES * MY_DECK_SLOTS);
    let mut batch_mask = Vec::with_capacity(MAX_WAVE_LEAVES * ACTION_SPACE_SIZE);
    let mut batch_priv = Vec::with_capacity(if use_any_oracle {
        MAX_WAVE_LEAVES * priv_dim
    } else {
        0
    });
    let mut batch_is_oracle = Vec::with_capacity(if use_any_oracle { MAX_WAVE_LEAVES } else { 0 });
    let mut batch_vals = Vec::with_capacity(MAX_WAVE_LEAVES);
    let fast_cap = if use_fast_leaf { MAX_WAVE_LEAVES } else { 0 };
    let mut fast_hashes: Vec<u64> = Vec::with_capacity(fast_cap);
    let mut fast_obs = Vec::with_capacity(fast_cap * ACTOR_OBS_DIM);
    let mut fast_tok = Vec::with_capacity(fast_cap * NUM_ENTITY_TOKENS);
    let mut fast_eq = Vec::with_capacity(fast_cap * CHAR_EQUIP_SLOTS);
    let mut fast_md = Vec::with_capacity(fast_cap * MY_DECK_SLOTS);
    let mut fast_mask = Vec::with_capacity(fast_cap * ACTION_SPACE_SIZE);
    let mut fast_vals = Vec::with_capacity(fast_cap);
    let mut path_scratch: Vec<(usize, usize)> = Vec::with_capacity(24);
    let mut sims_used = 0usize;

    if cfg.meucci_ep
        && let Some(ref mut pool) = opp_pool
    {
        let opp_hand_len = game.state.players[((observer ^ 1) & 1) as usize]
            .hands
            .len();
        pool.posterior
            .apply_meucci_ep(&root_belief, opp_hand_len, pool.unseen_budget);
    }
    // Persistent K coherent opponent particle worlds (reused from carryover check above on hit).
    let particles: Vec<GameV2> = if let Some(cp) = carried_particles {
        stats.carryover_hit = true;
        cp
    } else {
        let prepped_slots = opp_pool
            .as_ref()
            .map(|pool| precompute_weighted_slots(pool, &root_belief, cfg.belief_hand_order));
        let prepped_ref = prepped_slots
            .as_ref()
            .map(|(ws, hbw)| (ws.as_slice(), hbw.as_deref()));
        let w_mps = opp_pool
            .as_ref()
            .map_or(0.0f32, |pool| pool.posterior.mps_weight());
        let n_mps_quota = if cfg.blue_noise_particles && w_mps > 0.0 {
            if w_mps >= 0.99 {
                k_particles
            } else {
                ((k_particles as f32) * w_mps)
                    .round()
                    .clamp(0.0, k_particles as f32) as usize
            }
        } else {
            0
        };
        let n_tmpl = k_particles.saturating_sub(n_mps_quota).max(1);
        let u0_tmpl = (rng.next_u32() as f32) / 2_147_483_647.0;
        let mut fresh: Vec<GameV2> = Vec::with_capacity(k_particles);
        for k_idx in 0..k_particles {
            let stratified_u = if cfg.blue_noise_particles {
                let um = if w_mps > 0.0 {
                    if k_idx < n_mps_quota { 0.0 } else { 0.999 }
                } else {
                    0.999
                };
                let t_idx = k_idx.saturating_sub(n_mps_quota);
                let ut = ((u0_tmpl + (t_idx as f32)) / (n_tmpl as f32)).clamp(0.0, 0.999_999);
                Some((um, ut))
            } else {
                None
            };
            fresh.push(sample_belief_determinization_with_prepped(
                reg,
                game,
                observer,
                &root_belief,
                opp_pool.as_ref(),
                prepped_ref,
                cfg.blind_opp_deck,
                stratified_u,
                &mut rng,
            ));
        }
        // CRITICAL: shuffle after Blue-Noise quota generation so sequential `particle_cursor`
        // waves never visit MPS-first / template-second in order.
        if cfg.blue_noise_particles && fresh.len() > 1 {
            rng.shuffle(&mut fresh);
        }
        // M1 P0-1b: simultaneous-move `InitActives` particle marginalization.
        // UNCONDITIONALLY overwrites `chosen[opp]` on every particle (both seats!) to eliminate
        // Arena Seat-1 hidden-info leaks where Seat 0's real choice already sat in `ContStack`.
        // Evaluates up to 8 representative particles (`k_eval = k_len.min(8)`) to cut AMX overhead 4x.
        if root_kind == RootKind::InitActives && cfg.init_actives_marginalize && !fresh.is_empty() {
            let opp = (observer ^ 1) & 1;
            let k_len = fresh.len();
            let k_eval = k_len.min(8);
            let mut m_obs = vec![0.0f32; k_eval * ACTOR_OBS_DIM];
            let mut m_tok = vec![0i32; k_eval * NUM_ENTITY_TOKENS];
            let mut m_eq = vec![0i32; k_eval * CHAR_EQUIP_SLOTS];
            let mut m_md = vec![0i32; k_eval * MY_DECK_SLOTS];
            let mut m_mask = vec![0.0f32; k_eval * ACTION_SPACE_SIZE];
            let mut m_bits = vec![0u128; k_eval];
            let mut o_buf = [0.0f32; ACTOR_OBS_DIM];
            let mut t_buf = [0i32; NUM_ENTITY_TOKENS];
            let mut e_buf = [0i32; CHAR_EQUIP_SLOTS];
            let mut md_buf = [0i32; MY_DECK_SLOTS];
            let mut mk_buf = [0.0f32; ACTION_SPACE_SIZE];
            for (pi, det) in fresh.iter().take(k_eval).enumerate() {
                let mut opp_view = *det;
                if matches!(
                    opp_view.stack.top_frame(),
                    Some(retaim_core::v2::events::ContFrame::InitActives { .. })
                ) {
                    let _ = opp_view.stack.pop_frame();
                }
                let _ =
                    opp_view
                        .stack
                        .push_frame(retaim_core::v2::events::ContFrame::InitActives {
                            chosen: [255, 255],
                            next_who: opp,
                        });
                opp_view.state.waiting = WaitingV2::ChooseActive {
                    who: opp,
                    is_init: true,
                };
                let obits = opp_view.legal_action_bits(reg);
                m_bits[pi] = encode_actor(
                    &opp_view,
                    obits,
                    &mut o_buf,
                    &mut t_buf,
                    &mut e_buf,
                    &mut mk_buf,
                );
                encode_my_deck_ids(&opp_view, &mut md_buf);
                m_obs[pi * ACTOR_OBS_DIM..(pi + 1) * ACTOR_OBS_DIM].copy_from_slice(&o_buf);
                m_tok[pi * NUM_ENTITY_TOKENS..(pi + 1) * NUM_ENTITY_TOKENS].copy_from_slice(&t_buf);
                m_eq[pi * CHAR_EQUIP_SLOTS..(pi + 1) * CHAR_EQUIP_SLOTS].copy_from_slice(&e_buf);
                m_md[pi * MY_DECK_SLOTS..(pi + 1) * MY_DECK_SLOTS].copy_from_slice(&md_buf);
                m_mask[pi * ACTION_SPACE_SIZE..(pi + 1) * ACTION_SPACE_SIZE]
                    .copy_from_slice(&mk_buf);
            }
            let t_gpu0 = Instant::now();
            let opp_rows =
                eval.eval_leaves_deck(&m_obs, &m_tok, &m_eq, Some(&m_md), &m_mask, k_eval);
            stats.gpu_ms = stats
                .gpu_ms
                .saturating_add(t_gpu0.elapsed().as_millis().min(u32::MAX as u128) as u32);
            stats.gpu_evals = stats.gpu_evals.saturating_add(k_eval as u32);
            for (pi, det) in fresh.iter_mut().enumerate() {
                let src = pi % k_eval;
                let row = &opp_rows[src * LEAVES_STRIDE..src * LEAVES_STRIDE + ACTION_SPACE_SIZE];
                let sw_bits = m_bits[src] & ((1u128 << IDX_SKILL_BASE) - 1);
                let mut lp_sw = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
                lp_sw.copy_from_slice(row);
                let probs = masked_softmax_bits(&lp_sw, sw_bits);
                let u = (rng.next_u32() as f32) / 2_147_483_647.0;
                let mut cdf = 0.0f32;
                let mut chosen_slot = 0u8;
                let mut last_legal = 0u8;
                let mut picked = false;
                for slot in 0..3usize {
                    if ((sw_bits >> (IDX_SWITCH_BASE + slot)) & 1) != 0 {
                        last_legal = slot as u8;
                        cdf += probs[IDX_SWITCH_BASE + slot];
                        if u <= cdf {
                            chosen_slot = slot as u8;
                            picked = true;
                            break;
                        }
                    }
                }
                if !picked {
                    chosen_slot = last_legal;
                }
                let mut chosen = [255u8, 255u8];
                chosen[opp as usize] = chosen_slot;
                if matches!(
                    det.stack.top_frame(),
                    Some(retaim_core::v2::events::ContFrame::InitActives { .. })
                ) {
                    let _ = det.stack.pop_frame();
                }
                let _ = det
                    .stack
                    .push_frame(retaim_core::v2::events::ContFrame::InitActives {
                        chosen,
                        next_who: observer & 1,
                    });
                det.state.waiting = WaitingV2::ChooseActive {
                    who: observer & 1,
                    is_init: true,
                };
            }
        }
        if let (Some(fp), Some(co)) = (carry_fp, external_carryover) {
            let co_stats = CarryoverOppStats {
                opp_seen_n: stats.opp_seen_n,
                opp_hidden_rem: stats.opp_hidden_rem,
                opp_unseen_budget: stats.opp_unseen_budget,
                opp_n_tmpls: stats.opp_n_tmpls,
                opp_fallback_used: stats.opp_fallback_used,
                opp_pair_fallback_used: stats.opp_pair_fallback_used,
                opp_post_cands: stats.opp_post_cands,
            };
            capture_carryover(&fresh, observer, fp, co_stats, co);
        }
        fresh
    };
    let mut intra_pid_seen: HashSet<(u8, u64)> = HashSet::with_capacity(total_budget.min(2048));
    let root_round = game.state.round;
    let resample_rng_per_wave = root_kind.resamples_rng();
    let m_init = candidates.len().max(1);
    let chance_ring_len = (total_budget / (2 * m_init)).clamp(k_particles, 64);
    let mut particle_cursor = 0usize;
    let mut wave_slot_cursor = 0usize;
    let mut det_scratch: Vec<GameV2> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut last_finalist_pair: Option<(usize, usize)> = None;
    let mut final_phase_candidates: Vec<(usize, usize)> = Vec::new();

    let mut wave_pids = [0u8; 32];
    let mut wave_chance_slots = [0u8; 32];
    let mut wave_seeds = [0u32; 32];
    // 4. Parallel-prepared waves across Sequential Halving phases with inner-wave deadline checks
    'phase_loop: for phase in 0..num_phases {
        if candidates.len() <= 1 || sims_used >= total_budget {
            break;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            stats.stop_reason = "deadline";
            break;
        }
        let m_cur = candidates.len();
        let rem_budget = total_budget.saturating_sub(sims_used);
        let phases_left = num_phases.saturating_sub(phase).max(1);
        let phase_sims = (rem_budget / phases_left).max(m_cur).min(rem_budget);
        let visits_per_cand = (phase_sims / m_cur).max(1);
        let mut first_wave = phase == 0;

        let mut phase_sims_done = 0usize;
        let phase_target_sims = visits_per_cand.saturating_mul(m_cur);
        let mut zero_progress_waves = 0usize;
        let mut prev_wave_high_skip = false;
        while phase_sims_done < phase_target_sims && sims_used < total_budget {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                stats.stop_reason = "deadline";
                break 'phase_loop;
            }
            let cand_done = phase_sims_done / m_cur;
            let rem_cand = visits_per_cand.saturating_sub(cand_done).max(1);
            let mut max_reps = if eval.prefers_large_gpu_waves() {
                if cand_done < 8 {
                    2usize
                } else if cand_done < 32 {
                    4usize
                } else if m_cur == 2 || m_cur == 3 {
                    // Unlock wider waves strictly when all surviving finalists partition by
                    // particle_id (combat/stochastic roots) to avoid VL collapse on shared fast nodes.
                    let all_partitioned = candidates.iter().all(|&(_, ei)| {
                        let mut ci = tree.edges[ei].first_child;
                        if ci < 0 {
                            return false;
                        }
                        while ci >= 0 {
                            let ch = &tree.children[ci as usize];
                            if ch.node_idx >= 0
                                && tree.nodes[ch.node_idx as usize].particle_id == SHARED_PARTICLE
                            {
                                return false;
                            }
                            ci = ch.next_child;
                        }
                        true
                    });
                    if all_partitioned {
                        if m_cur == 2 {
                            16.min(k_particles)
                        } else {
                            10.min(k_particles)
                        }
                    } else if m_cur == 3 {
                        5
                    } else {
                        4
                    }
                } else {
                    match m_cur {
                        5 | 6 => 5,
                        _ => 4,
                    }
                }
            } else {
                2usize
            };
            if prev_wave_high_skip {
                max_reps = (max_reps / 2).max(2);
            }
            let was_first_wave = first_wave;
            let reps = if first_wave {
                first_wave = false;
                1
            } else {
                (MAX_WAVE_LEAVES / m_cur)
                    .clamp(1, max_reps.min(rem_cand))
                    .min(k_particles)
            };
            let prev_cand_done = cand_done;

            let target_bucket = if eval.uses_gpu_buckets() && !was_first_wave {
                eval.batch_bucket(m_cur.saturating_mul(reps).max(1))
            } else if eval.prefers_large_gpu_waves() && !was_first_wave && prev_cand_done >= 8 {
                m_cur.saturating_mul(reps).min(MAX_WAVE_LEAVES)
            } else {
                0
            };
            let max_extra_reps = target_bucket.saturating_mul(2).min(MAX_WAVE_LEAVES * 2);
            let mut cur_reps = reps;
            let mut extra_reps_used = 0usize;
            let mut wave_accepted = 0usize;
            let mut wave_skipped = 0usize;
            let mut wave_pid_used = 0u64;
            let mut wave_pids_dispatched = 0usize;

            pending.clear();
            let mut det_used = 0usize;
            batch_hashes.clear();
            batch_obs.clear();
            batch_tok.clear();
            batch_eq.clear();
            batch_md.clear();
            batch_mask.clear();
            batch_priv.clear();
            batch_is_oracle.clear();
            fast_hashes.clear();
            fast_obs.clear();
            fast_tok.clear();
            fast_eq.clear();
            fast_md.clear();
            fast_mask.clear();

            loop {
                // Stage 1: Common Random Numbers (CRN) across surviving root candidates within each wave
                // sharing persistent coherent particle worlds `0..K`, never reusing a `pid` in the same wave.
                let mut filled = 0usize;
                let mut probes = 0usize;
                let want = cur_reps.min(k_particles.saturating_sub(wave_pids_dispatched));
                let max_probes = if resample_rng_per_wave {
                    chance_ring_len.max(k_particles)
                } else {
                    k_particles
                };
                while filled < want && probes < max_probes {
                    let (chance_slot, pid, wseed) = if resample_rng_per_wave {
                        let cs = (wave_slot_cursor % chance_ring_len) as u8;
                        wave_slot_cursor = wave_slot_cursor.wrapping_add(1);
                        let p = (usize::from(cs) % k_particles) as u8;
                        (cs, p, stochastic_chance_seed(seed, cs))
                    } else {
                        let p = (particle_cursor % k_particles) as u8;
                        particle_cursor = particle_cursor.wrapping_add(1);
                        (0u8, p, rng.next_u32().max(1))
                    };
                    probes += 1;
                    let pbit = 1u64 << (pid as usize);
                    if (wave_pid_used & pbit) == 0 {
                        wave_pid_used |= pbit;
                        wave_pids[filled] = pid;
                        wave_chance_slots[filled] = chance_slot;
                        wave_seeds[filled] = wseed;
                        filled += 1;
                    }
                }
                if filled == 0 {
                    break;
                }
                cur_reps = filled;
                wave_pids_dispatched += filled;
                tasks.clear();
                for &(_act_idx, root_ei) in &candidates {
                    for r in 0..cur_reps {
                        tasks.push((root_ei, wave_pids[r], wave_chance_slots[r], wave_seeds[r]));
                    }
                }
                let det_base = det_used;
                let det_end = det_base + tasks.len();
                if det_scratch.len() < det_end {
                    let seed_game = particles[0];
                    det_scratch.resize(det_end, seed_game);
                }
                det_used = det_end;
                for (ti, &(_, pid, _cs, task_seed)) in tasks.iter().enumerate() {
                    let det = &mut det_scratch[det_base + ti];
                    particles[pid as usize].clone_into(det);
                    if resample_rng_per_wave {
                        let mut local_rng = MinStdRng::new(task_seed);
                        det.state.rng = RngV2::new_exact(local_rng.next_u32().max(1));
                        det.search_round_rng_salt = None;
                        det.search_roll_stratify = None;
                        if root_kind == RootKind::Mulligan {
                            shuffle_own_pile(det, observer, &mut local_rng);
                        }
                    } else {
                        // Cross-round Roll RNG CRN: every root candidate in particle `pid` rolls
                        // bit-identical Round R+1 dice even if one branch consumes RNG first.
                        let particle_salt = seed.wrapping_mul(0x9E37_79B1)
                            ^ (u32::from(pid).wrapping_add(1).wrapping_mul(0x85EB_CA77));
                        det.search_round_rng_salt = Some(particle_salt.max(1));
                        det.search_roll_stratify = cfg.stratified_roll_crn.then_some({
                            debug_assert!(k_particles <= 64);
                            (pid, k_particles as u8, seed.max(1))
                        });
                    }
                }

                // Stage 2: sequential tree descent with inner-wave deadline check
                to_encode.clear();
                for (ti, &(root_ei, pid, cs, _)) in tasks.iter().enumerate() {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        stats.stop_reason = "deadline";
                        break;
                    }
                    let det = &mut det_scratch[det_base + ti];
                    let effective_na_rho = if cfg.public_obs_merge {
                        0.0
                    } else {
                        cfg.na_st_mpc_rho
                    };
                    let Some((leaf_node, leaf_actor, term_opt, leaf_bits)) = tree
                        .descend_from_root_edge_inner_with_chance_slot(
                            reg,
                            det,
                            root_ei,
                            pid,
                            resample_rng_per_wave.then_some(cs),
                            cfg.c_puct,
                            &mut path_scratch,
                            true,
                            resample_rng_per_wave,
                            cfg.rpo_mcts,
                            root_round,
                            cfg.mg_round_cutoff,
                            effective_na_rho,
                            cfg.public_obs_merge,
                            &mut stats,
                        )
                    else {
                        stats.skipped_inflight = stats.skipped_inflight.saturating_add(1);
                        wave_skipped += 1;
                        continue;
                    };
                    sims_used += 1;
                    wave_accepted += 1;
                    let depth = path_scratch.len() as u16;
                    if depth > stats.max_depth {
                        stats.max_depth = depth;
                    }
                    stats.leaf_depth_sum = stats.leaf_depth_sum.saturating_add(depth as u32);
                    if let Some(tval) = term_opt {
                        stats.terminal_hits = stats.terminal_hits.saturating_add(1);
                        let rv = if leaf_actor == observer { tval } else { -tval } as f64;
                        if root_ei < n_root_edges && (pid as usize) < k_particles {
                            let idx = root_ei * k_particles + (pid as usize);
                            pq_sum[idx] += rv;
                            pq_sum2[idx] += rv * rv;
                            pq_cnt[idx] = pq_cnt[idx].saturating_add(1);
                        }
                        tree.backup(&path_scratch, leaf_actor, tval);
                        continue;
                    }
                    tree.apply_virtual_loss(&path_scratch);
                    to_encode.push(ToEncode {
                        leaf_node,
                        det_idx: det_base + ti,
                        leaf_actor,
                        root_ei,
                        pid,
                        bits: leaf_bits,
                        path: path_scratch.clone(),
                    });
                }

                if !to_encode.is_empty() {
                    // Stage 3: encode & hash non-terminal leaves (rayon-parallel for >= 16 leaves)
                    let det_slice = &det_scratch[..det_used];
                    let encode_one = |item: &ToEncode| -> EncodedLeaf {
                        let mut obs = [0.0f32; ACTOR_OBS_DIM];
                        let mut tok = [0i32; NUM_ENTITY_TOKENS];
                        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
                        let mut md = [0i32; MY_DECK_SLOTS];
                        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
                        let mut priv_vec = [0.0f32; V10_PRIVILEGED_DIM];
                        let leaf_game = &det_slice[item.det_idx];
                        let bits = encode_actor(
                            leaf_game, item.bits, &mut obs, &mut tok, &mut eq, &mut mask,
                        );
                        encode_my_deck_ids(leaf_game, &mut md);
                        let mut hash =
                            hash_mix_my_deck(hash_public_obs(&obs, &tok, &eq, bits), &md);
                        let is_oracle =
                            use_sym_oracle || (use_opp_oracle && item.leaf_actor != observer);
                        if is_oracle {
                            if is_v10 {
                                encode_critic_priv_v10(reg, &leaf_game.state, &mut priv_vec);
                            } else {
                                let p64: &mut [f32; PRIVILEGED_DIM] =
                                    (&mut priv_vec[..PRIVILEGED_DIM]).try_into().unwrap();
                                encode_critic_priv(reg, &leaf_game.state, p64);
                            }
                            hash = hash_mix_priv(hash, &priv_vec[..priv_dim]);
                        }
                        EncodedLeaf {
                            obs,
                            tok,
                            eq,
                            md,
                            mask,
                            priv_vec,
                            is_oracle,
                            bits,
                            hash,
                        }
                    };
                    let encoded: Vec<EncodedLeaf> = if to_encode.len() >= 16 {
                        to_encode.par_iter().map(encode_one).collect()
                    } else {
                        to_encode.iter().map(encode_one).collect()
                    };

                    // Stage 4: resolve cache hits immediately (reverting VL) & deduplicate misses.
                    // Two-Tier FastLeaf: `d == 1` (`path.len() == 1`) strictly uses Flagship;
                    // `d >= 2` checks Flagship cache first, then salted FastLeaf cache.
                    for (item, enc) in to_encode.drain(..).zip(encoded) {
                        let is_fast = use_fast_leaf && item.path.len() >= 2;
                        let fast_key = enc.hash ^ FAST_LEAF_HASH_SALT;
                        stats.intra_pid_tt_probes = stats.intra_pid_tt_probes.saturating_add(1);
                        if !intra_pid_seen
                            .insert((item.pid, if is_fast { fast_key } else { enc.hash }))
                        {
                            stats.intra_pid_tt_hits = stats.intra_pid_tt_hits.saturating_add(1);
                        }
                        let leaf_game = &det_slice[item.det_idx];
                        let cache_hit = eval_cache
                            .get(&enc.hash)
                            .or_else(|| is_fast.then(|| eval_cache.get(&fast_key)).flatten());
                        if let Some((cached_lp, cached_val)) = cache_hit {
                            stats.cache_hits = stats.cache_hits.saturating_add(1);
                            let rv = if item.leaf_actor == observer {
                                cached_val
                            } else {
                                -cached_val
                            } as f64;
                            if item.root_ei < n_root_edges && (item.pid as usize) < k_particles {
                                let idx = item.root_ei * k_particles + (item.pid as usize);
                                pq_sum[idx] += rv;
                                pq_sum2[idx] += rv * rv;
                                pq_cnt[idx] = pq_cnt[idx].saturating_add(1);
                            }
                            if let Some(ln) = item.leaf_node {
                                tree.expand_node_game(
                                    ln,
                                    item.leaf_actor,
                                    reg,
                                    leaf_game,
                                    &cached_lp,
                                    enc.bits,
                                    cached_val,
                                );
                            }
                            tree.revert_virtual_loss(&item.path);
                            tree.backup(&item.path, item.leaf_actor, cached_val);
                            continue;
                        }
                        let batch_slot = if is_fast {
                            if let Some(existing) =
                                fast_hashes.iter().position(|&eh| eh == fast_key)
                            {
                                stats.batch_dedup_hits = stats.batch_dedup_hits.saturating_add(1);
                                existing
                            } else {
                                let slot = fast_hashes.len();
                                fast_hashes.push(fast_key);
                                fast_obs.extend_from_slice(&enc.obs);
                                fast_tok.extend_from_slice(&enc.tok);
                                fast_eq.extend_from_slice(&enc.eq);
                                fast_md.extend_from_slice(&enc.md);
                                fast_mask.extend_from_slice(&enc.mask);
                                slot
                            }
                        } else if let Some(existing) =
                            batch_hashes.iter().position(|&eh| eh == enc.hash)
                        {
                            stats.batch_dedup_hits = stats.batch_dedup_hits.saturating_add(1);
                            existing
                        } else {
                            let slot = batch_hashes.len();
                            batch_hashes.push(enc.hash);
                            batch_obs.extend_from_slice(&enc.obs);
                            batch_tok.extend_from_slice(&enc.tok);
                            batch_eq.extend_from_slice(&enc.eq);
                            batch_md.extend_from_slice(&enc.md);
                            batch_mask.extend_from_slice(&enc.mask);
                            if use_any_oracle {
                                batch_priv.extend_from_slice(&enc.priv_vec[..priv_dim]);
                                batch_is_oracle.push(enc.is_oracle);
                            }
                            slot
                        };
                        pending.push(PendingLeaf {
                            leaf_node: item.leaf_node,
                            det_idx: item.det_idx,
                            leaf_actor: item.leaf_actor,
                            root_ei: item.root_ei,
                            pid: item.pid,
                            path: item.path,
                            bits: enc.bits,
                            batch_slot,
                            is_fast,
                        });
                    }
                }

                // When cache hits thin a GPU wave below `target_bucket`, boundedly collect extra
                // CRN reps to pack the batch without jumping into the next bucket.
                let bsz = batch_hashes.len() + fast_hashes.len();
                let rem_budget_now = total_budget.saturating_sub(sims_used);
                let rem_pids_in_wave = k_particles.saturating_sub(wave_pids_dispatched);
                let rem_cand_now =
                    visits_per_cand.saturating_sub((phase_sims_done + wave_accepted) / m_cur);
                if target_bucket > 1
                    && bsz > 0
                    && bsz < target_bucket
                    && rem_budget_now > 0
                    && rem_pids_in_wave > 0
                    && rem_cand_now > 0
                    && extra_reps_used < max_extra_reps
                    && !deadline.is_some_and(|d| Instant::now() >= d)
                {
                    let deficit = target_bucket - bsz;
                    let extra_reps = (deficit / m_cur)
                        .min(wave_pids.len())
                        .min(rem_pids_in_wave)
                        .min(rem_cand_now)
                        .min(rem_budget_now / m_cur)
                        .min(max_extra_reps - extra_reps_used);
                    if extra_reps > 0 {
                        cur_reps = extra_reps;
                        extra_reps_used += extra_reps;
                        continue;
                    }
                }
                break;
            }

            if !batch_hashes.is_empty() || !fast_hashes.is_empty() {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    stats.stop_reason = "deadline";
                    for p in &pending {
                        if let Some(ln) = p.leaf_node {
                            tree.nodes[ln].in_flight_expand = false;
                        }
                        tree.revert_virtual_loss(&p.path);
                    }
                    break 'phase_loop;
                }

                // Stage 5a: Flagship batch (`d == 1` or standalone).
                let (packed_vec, stride) = if !batch_hashes.is_empty() {
                    let bsz = batch_hashes.len();
                    let padded_bsz = eval.batch_bucket(bsz);
                    stats.gpu_evals = stats.gpu_evals.saturating_add(bsz as u32);
                    stats.padded_evals = stats
                        .padded_evals
                        .saturating_add(padded_bsz.saturating_sub(bsz) as u32);
                    let t_gpu0 = Instant::now();
                    let res = if use_any_oracle {
                        (
                            eval.eval_leaves_with_oracle_deck(
                                &batch_obs,
                                &batch_tok,
                                &batch_eq,
                                Some(&batch_md),
                                &batch_priv,
                                &batch_mask,
                                bsz,
                            ),
                            LEAVES_ORACLE_STRIDE,
                        )
                    } else {
                        // Zero-covariate-shift `V_pub` evaluation!
                        (
                            eval.eval_leaves_deck(
                                &batch_obs,
                                &batch_tok,
                                &batch_eq,
                                Some(&batch_md),
                                &batch_mask,
                                bsz,
                            ),
                            LEAVES_STRIDE,
                        )
                    };
                    stats.gpu_ms = stats
                        .gpu_ms
                        .saturating_add(t_gpu0.elapsed().as_millis().min(u32::MAX as u128) as u32);
                    res
                } else {
                    (Vec::new(), LEAVES_STRIDE)
                };

                // Stage 5b: FastLeaf batch (`d >= 2`, strictly salted in `MatchEvalCache`).
                let fast_packed_vec = if !fast_hashes.is_empty() {
                    let fbsz = fast_hashes.len();
                    let padded_fbsz = eval.batch_bucket(fbsz);
                    stats.gpu_evals = stats.gpu_evals.saturating_add(fbsz as u32);
                    stats.padded_evals = stats
                        .padded_evals
                        .saturating_add(padded_fbsz.saturating_sub(fbsz) as u32);
                    let t_gpu0 = Instant::now();
                    let res = eval.eval_fast_leaves_deck(
                        &fast_obs,
                        &fast_tok,
                        &fast_eq,
                        Some(&fast_md),
                        &fast_mask,
                        fbsz,
                    );
                    stats.gpu_ms = stats
                        .gpu_ms
                        .saturating_add(t_gpu0.elapsed().as_millis().min(u32::MAX as u128) as u32);
                    res
                } else {
                    Vec::new()
                };

                // Stage 6: cache & backpropagate only real entries
                batch_vals.clear();
                for (bi, &h) in batch_hashes.iter().enumerate() {
                    let row = &packed_vec[bi * stride..(bi + 1) * stride];
                    let mut lp_arr = [0.0f32; ACTION_SPACE_SIZE];
                    lp_arr.copy_from_slice(&row[..ACTION_SPACE_SIZE]);
                    let raw_v = if use_any_oracle && batch_is_oracle[bi] {
                        row[ACTION_SPACE_SIZE + 1]
                    } else {
                        row[ACTION_SPACE_SIZE]
                    };
                    let v_clamped = if raw_v.is_finite() {
                        raw_v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    batch_vals.push(v_clamped);
                    eval_cache.insert(h, (lp_arr, v_clamped));
                    rpc_unique_evals += 1;
                }

                fast_vals.clear();
                for (bi, &h) in fast_hashes.iter().enumerate() {
                    let row = &fast_packed_vec[bi * LEAVES_STRIDE..(bi + 1) * LEAVES_STRIDE];
                    let mut lp_arr = [0.0f32; ACTION_SPACE_SIZE];
                    lp_arr.copy_from_slice(&row[..ACTION_SPACE_SIZE]);
                    let raw_v = row[ACTION_SPACE_SIZE];
                    let v_clamped = if raw_v.is_finite() {
                        raw_v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    fast_vals.push(v_clamped);
                    eval_cache.insert(h, (lp_arr, v_clamped));
                    rpc_unique_evals += 1;
                }

                for p in &pending {
                    let (lrow, val) = if p.is_fast {
                        let row = &fast_packed_vec
                            [p.batch_slot * LEAVES_STRIDE..(p.batch_slot + 1) * LEAVES_STRIDE];
                        (&row[..ACTION_SPACE_SIZE], fast_vals[p.batch_slot])
                    } else {
                        let row = &packed_vec[p.batch_slot * stride..(p.batch_slot + 1) * stride];
                        (&row[..ACTION_SPACE_SIZE], batch_vals[p.batch_slot])
                    };
                    let rv = if p.leaf_actor == observer { val } else { -val } as f64;
                    if p.root_ei < n_root_edges && (p.pid as usize) < k_particles {
                        let idx = p.root_ei * k_particles + (p.pid as usize);
                        pq_sum[idx] += rv;
                        pq_sum2[idx] += rv * rv;
                        pq_cnt[idx] = pq_cnt[idx].saturating_add(1);
                    }
                    if let Some(ln) = p.leaf_node {
                        tree.expand_node_game(
                            ln,
                            p.leaf_actor,
                            reg,
                            &det_scratch[p.det_idx],
                            lrow,
                            p.bits,
                            val,
                        );
                    }
                    tree.revert_virtual_loss(&p.path);
                    tree.backup(&p.path, p.leaf_actor, val);
                }
            }

            phase_sims_done = phase_sims_done.saturating_add(wave_accepted);
            let cand_done_after = phase_sims_done / m_cur;
            prev_wave_high_skip = wave_skipped > wave_accepted;
            if wave_accepted == 0 {
                zero_progress_waves += 1;
                if zero_progress_waves >= 2 {
                    break;
                }
            } else {
                zero_progress_waves = 0;
            }

            // Probe-Then-Commit VOI fast exit + safe intra-phase early stopping.
            let check_voi = cfg.probe_voi
                && root_kind.allows_voi_probe_commit()
                && m_cur >= 2
                && cand_done_after >= 32
                && (cand_done_after / 32) > (prev_cand_done / 32);
            let check_std = (deadline.is_some() || cfg.adaptive_budget)
                && total_budget >= 512
                && m_cur >= 2
                && cand_done_after >= 128
                && (cand_done_after / 128) > (prev_cand_done / 128);
            if check_voi || check_std {
                let mut best_ei = candidates[0].1;
                let mut best_q = f32::NEG_INFINITY;
                let mut best_v = 0u32;
                let mut second_ei = candidates[0].1;
                let mut second_q = f32::NEG_INFINITY;
                let mut second_v = 0u32;
                let mut min_cand_v = u32::MAX;
                for &(_, ei) in &candidates {
                    let e = &tree.edges[ei];
                    min_cand_v = min_cand_v.min(e.visits);
                    let q = if e.visits > 0 {
                        e.value_sum / (e.visits as f32)
                    } else {
                        f32::NEG_INFINITY
                    };
                    if q > best_q {
                        second_ei = best_ei;
                        second_q = best_q;
                        second_v = best_v;
                        best_ei = ei;
                        best_q = q;
                        best_v = e.visits;
                    } else if q > second_q {
                        second_ei = ei;
                        second_q = q;
                        second_v = e.visits;
                    }
                }
                let q_gap = best_q - second_q;
                let cur_paired_crn = paired_crn_stats(
                    &pq_sum,
                    &pq_cnt,
                    k_particles,
                    n_root_edges,
                    best_ei,
                    second_ei,
                );
                let cur_paired_q_std = cur_paired_crn.map(|s| s.diff_std);
                let best_def_penalized = def_penalized_edges.get(best_ei).copied().unwrap_or(false);
                let req_second_v = (k_particles as u32).max(32);
                let voi_crn_ok = if k_particles >= 6 {
                    cur_paired_crn.is_some_and(|s| {
                        let se = s.diff_std / (s.n_shared as f32).sqrt();
                        s.n_shared >= 6
                            && s.diff_std.is_finite()
                            && s.diff_std < 0.12
                            && (q_gap - 2.58 * se) > 0.0
                    })
                } else {
                    cur_paired_q_std.is_some_and(|s| s < 0.12)
                };
                if check_voi
                    && best_v >= (k_particles as u32).saturating_mul(2).max(64)
                    && min_cand_v >= req_second_v
                    && stats.max_depth >= 3
                    && best_ei == top_prior_ei
                    && p_max >= 0.96
                    && q_gap >= 0.28
                    && voi_crn_ok
                    && !best_def_penalized
                {
                    stats.stop_reason = "voi_probe_commit";
                    break 'phase_loop;
                }
                if check_std && root_kind.allows_sibling_tie_stop() {
                    let sib_gk = tree.edges[best_ei].key.run_occ_group_key();
                    let best_non_sib = candidates
                        .iter()
                        .filter(|&&(_, ei)| tree.edges[ei].key.run_occ_group_key() != sib_gk)
                        .filter_map(|&(_, ei)| {
                            let e = &tree.edges[ei];
                            (e.visits > 0).then_some((ei, e.value_sum / (e.visits as f32)))
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(ei, _)| ei);
                    let non_sib_std = best_non_sib.map_or(cur_paired_q_std, |ns_ei| {
                        paired_crn_stats(
                            &pq_sum,
                            &pq_cnt,
                            k_particles,
                            n_root_edges,
                            best_ei,
                            ns_ei,
                        )
                        .map(|s| s.diff_std)
                    });
                    if sibling_tie_early_stop_ei(
                        &candidates,
                        &tree,
                        &def_penalized_edges,
                        Some(top_prior_ei),
                        best_ei,
                        second_ei,
                        best_q,
                        second_q,
                        best_v,
                        second_v,
                        non_sib_std,
                        cfg.adaptive_budget,
                    ) {
                        stats.stop_reason = "early_sibling_tie";
                        break 'phase_loop;
                    }
                }
                if check_std
                    && stats.max_depth >= 3
                    && let Some(reason) = adaptive_early_stop_reason(
                        best_v,
                        second_v.min(min_cand_v),
                        q_gap,
                        p_max,
                        best_ei == top_prior_ei,
                        cur_paired_crn,
                        best_def_penalized,
                        root_kind.allows_high_conf_stop(),
                        cfg.adaptive_budget,
                    )
                {
                    stats.stop_reason = reason;
                    break 'phase_loop;
                }
            }
        }

        // Halve surviving root candidates with bounded-prior score (prevents collapsed-prior veto).
        let max_visits = candidates
            .iter()
            .map(|&(_, ei)| tree.edges[ei].visits)
            .max()
            .unwrap_or(0);
        let max_cand_lp = candidates
            .iter()
            .map(|&(_, ei)| edge_root_lp[ei])
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        candidates.sort_by(|&(a1, ei1), &(a2, ei2)| {
            let e1 = &tree.edges[ei1];
            let e2 = &tree.edges[ei2];
            let q1 = if e1.visits > 0 {
                e1.value_sum / (e1.visits as f32)
            } else {
                root_v_pub
            };
            let q2 = if e2.visits > 0 {
                e2.value_sum / (e2.visits as f32)
            } else {
                root_v_pub
            };
            let rel1 = if edge_root_lp[ei1].is_finite() && max_cand_lp.is_finite() {
                edge_root_lp[ei1] - max_cand_lp
            } else {
                -4.0
            };
            let rel2 = if edge_root_lp[ei2].is_finite() && max_cand_lp.is_finite() {
                edge_root_lp[ei2] - max_cand_lp
            } else {
                -4.0
            };
            let root_rel1 = if edge_root_lp[ei1].is_finite() && root_max_lp.is_finite() {
                edge_root_lp[ei1] - root_max_lp
            } else {
                -4.0
            };
            let root_rel2 = if edge_root_lp[ei2].is_finite() && root_max_lp.is_finite() {
                edge_root_lp[ei2] - root_max_lp
            } else {
                -4.0
            };
            let mut s1 = halving_score_with_phase_and_ood(
                rel1,
                root_rel1,
                q1,
                e1.visits,
                max_visits,
                skip_ood_tail,
                prior_floor,
                ood_threshold,
            );
            let mut s2 = halving_score_with_phase_and_ood(
                rel2,
                root_rel2,
                q2,
                e2.visits,
                max_visits,
                skip_ood_tail,
                prior_floor,
                ood_threshold,
            );
            if ei1 < def_penalized_edges.len() && def_penalized_edges[ei1] {
                s1 -= 0.18;
            }
            if ei2 < def_penalized_edges.len() && def_penalized_edges[ei2] {
                s2 -= 0.18;
            }
            s2.total_cmp(&s1)
                .then_with(|| a1.cmp(&a2))
                .then_with(|| e1.sub_target.cmp(&e2.sub_target))
        });
        if candidates.len() >= 2 {
            last_finalist_pair = Some((candidates[0].1, candidates[1].1));
            if root_kind.allows_quantal_eps_pool()
                && cfg.quantal_eps_pool.is_finite()
                && cfg.quantal_eps_pool > 0.0
            {
                final_phase_candidates.clear();
                final_phase_candidates.extend_from_slice(&candidates);
            }
        }
        // Live-deadline early stopping before truncating survivors (avoids m=2 -> 1 dead code).
        // Rank by true raw Q across ALL surviving candidates (not penalized `halving_score`).
        if (deadline.is_some() || cfg.adaptive_budget)
            && total_budget >= 512
            && phase + 1 < num_phases
            && candidates.len() >= 2
        {
            let mut best_ei = candidates[0].1;
            let mut best_q = f32::NEG_INFINITY;
            let mut best_v = 0u32;
            let mut second_ei = candidates[0].1;
            let mut second_q = f32::NEG_INFINITY;
            let mut second_v = 0u32;
            let mut min_cand_v = u32::MAX;
            for &(_, ei) in &candidates {
                let e = &tree.edges[ei];
                min_cand_v = min_cand_v.min(e.visits);
                let q = if e.visits > 0 {
                    e.value_sum / (e.visits as f32)
                } else {
                    f32::NEG_INFINITY
                };
                if q > best_q {
                    second_ei = best_ei;
                    second_q = best_q;
                    second_v = best_v;
                    best_ei = ei;
                    best_q = q;
                    best_v = e.visits;
                } else if q > second_q {
                    second_ei = ei;
                    second_q = q;
                    second_v = e.visits;
                }
            }
            if best_v > 0 && second_v > 0 {
                let q_gap = best_q - second_q;
                let cur_paired_crn = paired_crn_stats(
                    &pq_sum,
                    &pq_cnt,
                    k_particles,
                    n_root_edges,
                    best_ei,
                    second_ei,
                );
                let cur_paired_q_std = cur_paired_crn.map(|s| s.diff_std);
                let best_def_penalized = def_penalized_edges.get(best_ei).copied().unwrap_or(false);
                if root_kind.allows_sibling_tie_stop() {
                    let sib_gk = tree.edges[best_ei].key.run_occ_group_key();
                    let best_non_sib = candidates
                        .iter()
                        .filter(|&&(_, ei)| tree.edges[ei].key.run_occ_group_key() != sib_gk)
                        .filter_map(|&(_, ei)| {
                            let e = &tree.edges[ei];
                            (e.visits > 0).then_some((ei, e.value_sum / (e.visits as f32)))
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(ei, _)| ei);
                    let non_sib_std = best_non_sib.map_or(cur_paired_q_std, |ns_ei| {
                        paired_crn_stats(
                            &pq_sum,
                            &pq_cnt,
                            k_particles,
                            n_root_edges,
                            best_ei,
                            ns_ei,
                        )
                        .map(|s| s.diff_std)
                    });
                    if sibling_tie_early_stop_ei(
                        &candidates,
                        &tree,
                        &def_penalized_edges,
                        Some(top_prior_ei),
                        best_ei,
                        second_ei,
                        best_q,
                        second_q,
                        best_v,
                        second_v,
                        non_sib_std,
                        cfg.adaptive_budget,
                    ) {
                        stats.stop_reason = "early_sibling_tie";
                        break;
                    }
                }
                if stats.max_depth >= 3
                    && let Some(reason) = adaptive_early_stop_reason(
                        best_v,
                        second_v.min(min_cand_v),
                        q_gap,
                        p_max,
                        best_ei == top_prior_ei,
                        cur_paired_crn,
                        best_def_penalized,
                        root_kind.allows_high_conf_stop(),
                        cfg.adaptive_budget,
                    )
                {
                    stats.stop_reason = reason;
                    break;
                }
            }
        }
        if phase + 1 < num_phases {
            let keep = m_cur.div_ceil(2).max(1);
            candidates.truncate(keep);
        }
        // Floored deadband trim: winning-side ONLY (`root_v_pub >= 0.95` AND Phase 0 surviving
        // best `q0 >= 0.90`, with low inter-world disagreement `<= 0.20`). Never cut budget when
        // losing (`root_v_pub <= -0.95`), and never hard-abort after Phase 0 with zero Phase-1+
        // refinement — trim remaining budget to 1/3; subsequent phases rebalance dynamically via `rem_budget / phases_left`.
        // all remaining Sequential Halving phases so finalists still receive deep playouts.
        if phase == 0
            && phase + 1 < num_phases
            && total_budget >= 32
            && root_kind.allows_high_conf_stop()
            && stats.max_depth >= 2
            && root_v_pub >= 0.95
            && !candidates.is_empty()
        {
            let best_ei = candidates[0].1;
            let best_e = &tree.edges[best_ei];
            let best_q0 = if best_e.visits > 0 {
                best_e.value_sum / (best_e.visits as f32)
            } else {
                root_v_pub
            };
            let best_def_pen = def_penalized_edges.get(best_ei).copied().unwrap_or(false);
            let q_gap_ok = if candidates.len() >= 2 {
                let max_other_q0 = candidates[1..]
                    .iter()
                    .filter_map(|&(_, ei)| {
                        let e = &tree.edges[ei];
                        (e.visits > 0).then_some(e.value_sum / (e.visits as f32))
                    })
                    .fold(f32::NEG_INFINITY, f32::max);
                max_other_q0.is_finite() && (best_q0 - max_other_q0) >= 0.15
            } else {
                true
            };
            let paired = (candidates.len() >= 2)
                .then(|| {
                    paired_crn_stats(
                        &pq_sum,
                        &pq_cnt,
                        k_particles,
                        n_root_edges,
                        candidates[0].1,
                        candidates[1].1,
                    )
                })
                .flatten();
            let mut high_var_trim =
                paired.is_some_and(|s| !s.diff_std.is_finite() || s.diff_std > 0.20);
            if k_particles >= 6 && candidates.len() >= 2 && paired.is_none() {
                high_var_trim = true;
            }
            if best_q0 >= 0.90 && q_gap_ok && !high_var_trim && !best_def_pen {
                let rem = total_budget.saturating_sub(sims_used);
                let rem_phases = num_phases - 1 - phase;
                let trimmed_rem = (rem / 3).max(candidates.len().saturating_mul(rem_phases));
                let deadband_cap = sims_used.saturating_add(trimmed_rem);
                if deadband_cap < total_budget {
                    total_budget = deadband_cap;
                    stats.stop_reason = "deadband_trim";
                }
            }
        }
    }

    // Final selection: choose strictly from surviving `candidates` (never resurrect eliminated edges
    // on deadline-truncated runs), keeping an LCB tiebreak, low-visit / stochastic prior weight,
    // variance-coupled prior skepticism when paired worlds disagree (`> 0.25`), and pre-halving
    // `root_max_lp`-anchored OOD tail penalty.
    let (action_idx, sub_target, best_q) = {
        let surv_max_v = candidates
            .iter()
            .map(|&(_, ei)| tree.edges[ei].visits)
            .max()
            .unwrap_or(0);
        let surv_max_lp = candidates
            .iter()
            .map(|&(_, ei)| edge_root_lp[ei])
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let var_anchor = high_var_prior_anchor(&candidates, &edge_root_lp, &def_penalized_edges);
        let base_prior_w = 0.08 / (1.0 + (surv_max_v as f32) / 8.0);
        let final_prior_w = base_prior_w.max(prior_floor);
        let dro_pens = if candidates.len() == 2 && cfg.dro_beta > 0.0 {
            compute_sde_erm_finalist_penalties(
                &pq_sum,
                &pq_sum2,
                &pq_cnt,
                k_particles,
                n_root_edges,
                candidates[0].1,
                candidates[1].1,
                cfg.dro_beta,
            )
        } else {
            [0.0, 0.0]
        };
        let mut best_finalist: Option<(usize, u8, f32, f32)> = None;
        for (ci, &(a, ei)) in candidates.iter().enumerate() {
            let e = &tree.edges[ei];
            let q = if e.visits > 0 {
                (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0)
            } else {
                root_v_pub
            };
            let bounded_rel = if edge_root_lp[ei].is_finite() && surv_max_lp.is_finite() {
                (edge_root_lp[ei] - surv_max_lp).clamp(-4.0, 0.0)
            } else {
                -4.0
            };
            let root_rel = if edge_root_lp[ei].is_finite() && root_max_lp.is_finite() {
                edge_root_lp[ei] - root_max_lp
            } else {
                -4.0
            };
            let var_prior_pen = if let Some((anchor_lp, anchor_ei)) = var_anchor
                && ei != anchor_ei
                && edge_root_lp[ei].is_finite()
                && candidates.len() >= 2
            {
                let pair_attr_std =
                    paired_crn_stats(&pq_sum, &pq_cnt, k_particles, n_root_edges, ei, anchor_ei)
                        .map(challenger_attributed_std);
                high_var_prior_penalty(
                    edge_root_lp[ei] - anchor_lp,
                    pair_attr_std,
                    !root_kind.allows_high_var_penalty(),
                )
            } else {
                0.0
            };
            let ood_tail = ood_tail_penalty(root_rel, skip_ood_tail, ood_threshold);
            let lcb_tiebreak = if e.visits > 0 {
                0.06 / (e.visits as f32).sqrt()
            } else {
                0.5
            };
            let def_pen = if ei < def_penalized_edges.len() && def_penalized_edges[ei] {
                -0.18
            } else {
                0.0
            };
            let dro_pen = if ci < 2 { dro_pens[ci] } else { 0.0 };
            let score = q - lcb_tiebreak
                + final_prior_w * bounded_rel
                + var_prior_pen
                + ood_tail
                + def_pen
                + dro_pen;
            if best_finalist.is_none_or(|(ba, bst, _, bs)| {
                score > bs || (score == bs && (a, e.sub_target) < (ba, bst))
            }) {
                best_finalist = Some((a, e.sub_target, q, score));
            }
        }
        let det_choice =
            best_finalist
                .map(|(a, st, q, _)| (a, st, q))
                .unwrap_or((first_legal, 0, root_v_pub));
        if root_kind.allows_quantal_eps_pool()
            && cfg.quantal_eps_pool.is_finite()
            && cfg.quantal_eps_pool > 0.0
        {
            let pool_src = if candidates.len() >= 2 {
                &candidates
            } else {
                &final_phase_candidates
            };
            let any_non_def_pen = pool_src
                .iter()
                .any(|&(_, ei)| !(ei < def_penalized_edges.len() && def_penalized_edges[ei]));
            let mut pool_entries: [(usize, f32, u32); MAX_SEMANTIC_EDGES] =
                [(0, 0.0, 0); MAX_SEMANTIC_EDGES];
            let mut n_pool_entries = 0usize;
            for &(a, ei) in pool_src {
                if any_non_def_pen && ei < def_penalized_edges.len() && def_penalized_edges[ei] {
                    continue;
                }
                let e = &tree.edges[ei];
                if e.visits > 0 && n_pool_entries < MAX_SEMANTIC_EDGES {
                    let q = (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0);
                    let packed = (a << 4) | usize::from(e.sub_target & 0xF);
                    pool_entries[n_pool_entries] = (packed, q, e.visits);
                    n_pool_entries += 1;
                }
            }
            select_quantal_eps_pool_action(
                &pool_entries[..n_pool_entries],
                cfg.quantal_eps_pool,
                seed,
                root_obs_hash,
            )
            .map(|(packed, pq)| (packed >> 4, (packed & 0xF) as u8, pq))
            .unwrap_or(det_choice)
        } else {
            det_choice
        }
    };
    let mut all_root: Vec<SearchCandidate> = Vec::with_capacity(tree.edges.len());
    let mut ei = tree.nodes[0].first_edge;
    while ei >= 0 {
        let e = &tree.edges[ei as usize];
        let q = if e.visits > 0 {
            (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0)
        } else {
            root_v_pub
        };
        let (pv_actors, pv_actions, pv_is_same_round_action, pv_len) =
            extract_pv(&tree, ei as usize, root_round, e.action_idx as usize);
        all_root.push(SearchCandidate {
            action_idx: e.action_idx as usize,
            sub_target: e.sub_target,
            visits: e.visits,
            q,
            prior: e.prior,
            pv_actors,
            pv_actions,
            pv_is_same_round_action,
            pv_len,
        });
        ei = e.next_edge;
    }
    all_root.sort_by(|a, b| {
        (b.action_idx == action_idx && b.sub_target == sub_target)
            .cmp(&(a.action_idx == action_idx && a.sub_target == sub_target))
            .then_with(|| b.visits.cmp(&a.visits))
            .then_with(|| b.q.total_cmp(&a.q))
            .then_with(|| b.prior.total_cmp(&a.prior))
            .then_with(|| a.action_idx.cmp(&b.action_idx))
            .then_with(|| a.sub_target.cmp(&b.sub_target))
    });
    let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
    let top_len = all_root.len().min(MAX_REPORTED_CANDIDATES);
    top_candidates[..top_len].copy_from_slice(&all_root[..top_len]);

    // Finalize diagnostic rollups (prior rank, rel_lp, world value dispersion, opp unseen stats).
    let mut chosen_lp = f32::NEG_INFINITY;
    let mut re_find = tree.nodes[0].first_edge;
    while re_find >= 0 {
        let e = &tree.edges[re_find as usize];
        if e.action_idx as usize == action_idx && e.sub_target == sub_target {
            chosen_lp = edge_root_lp[re_find as usize];
            break;
        }
        re_find = e.next_edge;
    }
    stats.chosen_rel_lp = if chosen_lp.is_finite() && root_max_lp.is_finite() {
        chosen_lp - root_max_lp
    } else {
        0.0
    };
    let mut prior_rank = 0u16;
    let mut re = tree.nodes[0].first_edge;
    while re >= 0 {
        let e = &tree.edges[re as usize];
        let a = e.action_idx as usize;
        let elp = edge_root_lp[re as usize];
        if (a != action_idx || e.sub_target != sub_target) && elp.is_finite() && elp > chosen_lp {
            prior_rank = prior_rank.saturating_add(1);
        }
        re = e.next_edge;
    }
    stats.chosen_prior_rank = prior_rank;
    {
        let mut total_cnt = 0u64;
        let mut total_sum = 0.0f64;
        for (&s, &c) in pq_sum.iter().zip(pq_cnt.iter()) {
            total_sum += s;
            total_cnt += u64::from(c);
        }
        if total_cnt > 0 {
            stats.world_v_mean = (total_sum / (total_cnt as f64)) as f32;
        }
        let pair = if candidates.len() >= 2 {
            Some((candidates[0].1, candidates[1].1))
        } else {
            last_finalist_pair
        };
        if let Some((ei_a, ei_b)) = pair
            && let Some(s) =
                paired_crn_stats(&pq_sum, &pq_cnt, k_particles, n_root_edges, ei_a, ei_b)
        {
            stats.world_q_std = s.diff_std;
        }
    }
    // Count visits on unseen opponent edges (`prior_count == 0`).
    for ni in 1..tree.nodes.len() {
        if tree.nodes[ni].actor == observer {
            continue;
        }
        let mut e_i = tree.nodes[ni].first_edge;
        let mut best_opp_v = 0u32;
        let mut best_opp_unseen = false;
        while e_i >= 0 {
            let e = &tree.edges[e_i as usize];
            if e.prior_count == 0 {
                stats.opp_unseen_visits = stats.opp_unseen_visits.saturating_add(e.visits);
            }
            if e.visits > best_opp_v {
                best_opp_v = e.visits;
                best_opp_unseen = e.prior_count == 0;
            }
            e_i = e.next_edge;
        }
        if best_opp_v > 0 && best_opp_unseen {
            stats.opp_unseen_picks = stats.opp_unseen_picks.saturating_add(1);
        }
    }

    let decision = SearchDecision {
        action_idx,
        sub_target,
        root_v_pub,
        best_q,
        sims_used,
        unique_evals: rpc_unique_evals,
        used_lethal: false,
        top_candidates,
        top_len,
        stats,
    };
    let exit = exit_c_scale.map(|c_scale_raw| {
        let c_scale = if c_scale_raw.is_finite() {
            c_scale_raw
        } else {
            0.0
        };
        let mut total_visits = 0u32;
        let mut visited_prior_sum = 0.0f32;
        let mut weighted_q_sum = 0.0f32;
        let mut re_i = tree.nodes[0].first_edge;
        while re_i >= 0 {
            let e = &tree.edges[re_i as usize];
            if e.visits > 0 {
                let p = if e.prior.is_finite() {
                    e.prior.max(0.0)
                } else {
                    0.0
                };
                let q_raw = e.value_sum / (e.visits as f32);
                let q = if q_raw.is_finite() {
                    q_raw.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                total_visits = total_visits.saturating_add(e.visits);
                visited_prior_sum += p;
                weighted_q_sum += p * q;
            }
            re_i = e.next_edge;
        }
        if !root_kind.is_exit_policy_valid_root() || total_visits == 0 {
            return SearchExitTarget {
                decision,
                pi_exit: masked_softmax_bits(&raw_root_lp, root_bits),
                v_mix: root_v_pub,
                policy_valid: false,
            };
        }
        let v_mix = if visited_prior_sum > 1e-6 {
            let vm_raw = (root_v_pub + (total_visits as f32 / visited_prior_sum) * weighted_q_sum)
                / (1.0 + total_visits as f32);
            if vm_raw.is_finite() {
                vm_raw.clamp(-1.0, 1.0)
            } else {
                root_v_pub
            }
        } else {
            root_v_pub
        };
        let mut logits = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
        let mut scan = root_bits;
        while scan != 0 {
            let a = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let base_key_no_sub =
                semantic_move_key_for_node_sub(reg, &game.state, a, false, root_hand_order_live, 0)
                    .0
                    & !(0xFu64 << 32);
            let mut best_sub_q: Option<f32> = None;
            let mut ei_s = tree.nodes[0].first_edge;
            while ei_s >= 0 {
                let e = &tree.edges[ei_s as usize];
                if (e.key.0 & !(0xFu64 << 32)) == base_key_no_sub && e.visits > 0 {
                    let cq_raw = e.value_sum / (e.visits as f32);
                    let cq = if cq_raw.is_finite() {
                        cq_raw.clamp(-1.0, 1.0)
                    } else {
                        v_mix
                    };
                    best_sub_q = Some(best_sub_q.map_or(cq, |prev| prev.max(cq)));
                }
                ei_s = e.next_edge;
            }
            let completed_q = best_sub_q.unwrap_or(v_mix);
            let base_lp = if raw_root_lp[a].is_finite() {
                raw_root_lp[a]
            } else {
                -20.0
            };
            logits[a] = base_lp + c_scale * (completed_q - v_mix);
        }
        SearchExitTarget {
            decision,
            pi_exit: masked_softmax_bits(&logits, root_bits),
            v_mix,
            policy_valid: true,
        }
    });
    (decision, exit)
}

#[cfg(test)]
#[path = "search_nn_tests.rs"]
mod tests;
