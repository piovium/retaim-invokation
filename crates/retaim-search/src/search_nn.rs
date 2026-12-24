// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v5.2 Gumbel Sequential Halving (`g = 0` at test time) + Coherent-Particle SO-ISMCTS:
// - Iterative-deepening lethal DFS (`depth 1..=9`, Dynamic POR + CDCL proof-depth TT, 1024 nodes, <=10 ms, ∀ ChooseActive, DeclareEnd summon kills)
// - Shared observer prefix + `particle_id`-partitioned opponent nodes over a flat `Vec<SoChild>` arena
// - Persistent `K = num_worlds.clamp(1, 32)` coherent particles sampled from `OppDeckPosterior` (whole-deck Bayesian template posterior)
// - 1-edge opponent tuning collapse (`SemanticMoveKey::pack(4, 0, 0, 0)`) keeping observer tuning uncollapsed
// - Duplicate unattached hand-card prior summing + lowest legal `action_idx` stepping per world
// - Root evaluated ONCE via `forward_search_with_belief` -> `(prior, V_pub, belief[64])`
// - Zero-covariate-shift leaf evaluation via decoupled `V_pub(ctx)` (`forward_search`) + FNV-1a cache
// - Rules-legal universal Bayesian determinization from `REGISTRY_V2` + `decks/universal.toml` (zero hidden-info peeking!)
// - Zero-virtual-loss root waves via Gumbel Sequential Halving (`g = 0` deterministic test-time ranking)
// - Hard `Instant` deadline bounding compatible with live `SSERpc.timer` + finer GPU buckets `[8, 16, 24, 32, 48, 64]`.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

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
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, NUM_THREAT_BUCKETS, PRIVILEGED_DIM,
    encode_actor_f32_mask, encode_critic_priv, threat_bucket_for_def,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::defs::{EntityDefV2, RegistryV2, SkillDefV2};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::generated::registry::REGISTRY_V2;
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
const MAX_WAVE_LEAVES: usize = 64;
/// Maximum entries kept in a match-scoped stateless `MatchEvalCache` (~8.5 MB/room).
pub const MATCH_EVAL_CACHE_CAP: usize = 16_384;

/// Match-scoped bounded evaluation cache storing strictly stateless `(obs+mask+r0) -> (log_probs, v_pub)`.
/// NEVER stores `particles` or `SoTree` state; safe to reuse across RPCs under immutable weights.
#[derive(Clone, Debug, Default)]
pub struct MatchEvalCache {
    map: HashMap<u64, ([f32; ACTION_SPACE_SIZE], f32)>,
}

impl MatchEvalCache {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            map: HashMap::with_capacity(cap.min(MATCH_EVAL_CACHE_CAP)),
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
    }

    #[inline]
    pub fn get(&self, key: &u64) -> Option<&([f32; ACTION_SPACE_SIZE], f32)> {
        self.map.get(key)
    }

    #[inline]
    pub fn insert(&mut self, key: u64, val: ([f32; ACTION_SPACE_SIZE], f32)) {
        if self.map.len() >= MATCH_EVAL_CACHE_CAP && !self.map.contains_key(&key) {
            self.map.clear();
        }
        self.map.insert(key, val);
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
const OPP_TUNE_COLLAPSED_KEY: SemanticMoveKey = SemanticMoveKey::pack(4, 0, 0, 0);

// Guard 12-bit `SemanticMoveKey` def_idx / skill_idx (4095 reserved for sentinel), 3-bit target_slot, and threat-bucket bounds at compile time.
const _: () = assert!(REGISTRY_V2.entities.len() < 4095);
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
    /// Threshold on pre-halving `root_rel_lp` below which Action roots incur linear OOD tail penalty.
    pub ood_tail_threshold: f32,
    /// Minimum number of top-prior root candidates preserved by Action-root nucleus pruning.
    pub root_min_keep: usize,
    /// Opt-in posterior tilt favoring unseen burst-staple cards (`0.0` = disabled, clamped to `[0.0, 3.0]`).
    pub opp_burst_tilt: f32,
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
            ood_tail_threshold: DEFAULT_OOD_TAIL_THRESHOLD,
            root_min_keep: 2,
            opp_burst_tilt: 0.0,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SemanticMoveKey(u32);

impl SemanticMoveKey {
    #[inline]
    const fn pack(kind: u8, def_idx: u16, target_slot: u8, att_sig: u16) -> Self {
        let k = (kind as u32) & 0x7;
        let d = (def_idx as u32) & 0xFFF;
        let t = (target_slot as u32) & 0x7;
        let a = (att_sig as u32) & 0x3FFF;
        Self(k | (d << 3) | (t << 15) | (a << 18))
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

    #[inline]
    fn from_state_action(reg: &RegistryV2, state: &GameStateV2, action_idx: usize) -> Self {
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
                Self::pack(1, sidx, slot as u8, 0)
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
                Self::pack(2, tech_sidx, 0, 0)
            }
            IDX_PLAY_BASE..IDX_TUNE_BASE => {
                let rel = action_idx - IDX_PLAY_BASE;
                let hand_idx = rel / PLAY_TARGETS_PER_CARD;
                let target_slot = (rel % PLAY_TARGETS_PER_CARD) as u8;
                if let Some(hc) = p.hands.as_slice().get(hand_idx) {
                    let att_sig = Self::hand_card_att_sig(p, hc.uid);
                    Self::pack(3, hc.def_idx, target_slot, att_sig)
                } else {
                    Self::pack(3, INVALID_DEF & 0xFFF, target_slot, hand_idx as u16)
                }
            }
            IDX_TUNE_BASE..IDX_DECLARE_END => {
                let hand_idx = action_idx - IDX_TUNE_BASE;
                if let Some(hc) = p.hands.as_slice().get(hand_idx) {
                    let att_sig = Self::hand_card_att_sig(p, hc.uid);
                    Self::pack(4, hc.def_idx, 0, att_sig)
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

#[inline]
fn semantic_move_key_for_node(
    reg: &RegistryV2,
    state: &GameStateV2,
    action_idx: usize,
    is_opp_node: bool,
) -> SemanticMoveKey {
    if is_opp_node && (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&action_idx) {
        OPP_TUNE_COLLAPSED_KEY
    } else {
        SemanticMoveKey::from_state_action(reg, state, action_idx)
    }
}

#[inline]
const fn child_route_key_stoch(
    outcome_key: u16,
    next_actor: u8,
    root_actor: u8,
    parent_particle_id: u8,
    particle_id: u8,
    force_particle: bool,
) -> (u32, u8) {
    let child_pid =
        if force_particle || next_actor != root_actor || parent_particle_id != SHARED_PARTICLE {
            particle_id
        } else {
            SHARED_PARTICLE
        };
    ((outcome_key as u32) | ((child_pid as u32) << 16), child_pid)
}

#[cfg(test)]
#[inline]
const fn child_route_key(
    outcome_key: u16,
    next_actor: u8,
    root_actor: u8,
    parent_particle_id: u8,
    particle_id: u8,
) -> (u32, u8) {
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
/// Supports arbitrarily many `(outcome_key, particle_id)` children with zero overflow/collision.
#[derive(Clone, Copy, Debug)]
struct SoChild {
    route_key: u32,
    node_idx: i32,
    next_child: i32, // -1 = end of linked child list for owning `SoEdge`
}

#[derive(Clone, Copy)]
struct SoEdge {
    key: SemanticMoveKey,
    action_idx: u8, // Representative legal action index (highest-prior for collapsed opp tuning, else lowest)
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
}

/// Group all legal bits in `bits` by semantic key, summing softmax probabilities across
/// duplicate unattached cards. On opponent-acting nodes (`is_opp_node == true`), collapses
/// all `ElementalTuning` bits (`57..67`) into a single `OPP_TUNE_COLLAPSED_KEY` edge keeping
/// the highest-prior legal tuning action index; elsewhere keeps the lowest legal `action_idx`.
#[inline]
fn build_semantic_groups(
    reg: &RegistryV2,
    state: &GameStateV2,
    bits: u128,
    log_probs_row: &[f32],
    is_opp_node: bool,
    out: &mut [(SemanticMoveKey, u8, f32); ACTION_SPACE_SIZE],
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
    let mut n_groups = 0usize;
    let mut best_tune_p = f32::NEG_INFINITY;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let key = semantic_move_key_for_node(reg, state, a, is_opp_node);
        let lp = log_probs_row[a];
        let p = if sum.is_finite() && sum > 0.0 && lp.is_finite() && max_lp.is_finite() {
            (lp - max_lp).exp() / sum
        } else if total_bits > 0 {
            1.0 / (total_bits as f32)
        } else {
            0.0
        };
        if let Some(existing) = out[..n_groups].iter_mut().find(|g| g.0 == key) {
            existing.2 += p;
            if is_opp_node && key == OPP_TUNE_COLLAPSED_KEY && p > best_tune_p {
                best_tune_p = p;
                existing.1 = a as u8;
            }
        } else if n_groups < ACTION_SPACE_SIZE {
            if is_opp_node && key == OPP_TUNE_COLLAPSED_KEY {
                best_tune_p = p;
            }
            out[n_groups] = (key, a as u8, p);
            n_groups += 1;
        }
    }
    n_groups
}

/// Zero-alloc lookup table mapping each legal semantic key in `state` to its lowest legal `action_idx`.
#[inline]
fn build_legal_semantic_reps(
    reg: &RegistryV2,
    state: &GameStateV2,
    bits: u128,
    is_opp_node: bool,
    out: &mut [(SemanticMoveKey, u8); ACTION_SPACE_SIZE],
) -> usize {
    let mut n = 0usize;
    let mut scan = bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let key = semantic_move_key_for_node(reg, state, a, is_opp_node);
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
        legal_reps: &[(SemanticMoveKey, u8)],
        rho: f32,
        out_deltas: &mut [f32; ACTION_SPACE_SIZE],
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

        let mut pi_bar = [0.0f32; ACTION_SPACE_SIZE];
        let mut pi_cur = [0.0f32; ACTION_SPACE_SIZE];
        let inv_n_reps = 1.0 / (n_reps as f32);
        for (pid, &tot_v) in pid_visits.iter().enumerate() {
            if tot_v < 3 && pid != cur_pid {
                continue;
            }
            let mut n_a = [0u32; ACTION_SPACE_SIZE];
            let mut p_a = [0.0f32; ACTION_SPACE_SIZE];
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
                    if let Some(r) = legal_reps.iter().position(|&(k, _)| k == e.key) {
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
        route_key: u32,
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
        let was_expanded = self.nodes[node_idx].expanded;
        let is_opp_node = actor != self.nodes[0].actor;
        if was_expanded && (self.nodes[node_idx].actor != actor || is_opp_node) {
            // Partitioned opponent nodes expand exactly ONCE with full normalized policy priors.
            self.nodes[node_idx].in_flight_expand = false;
            return;
        }
        let mut groups = [(SemanticMoveKey(0), 0u8, 0.0f32); ACTION_SPACE_SIZE];
        let n_groups =
            build_semantic_groups(reg, state, bits, log_probs_row, is_opp_node, &mut groups);
        let mut head = self.nodes[node_idx].first_edge;
        let mut added = false;
        for &(key, rep_a, prior_sum) in &groups[..n_groups] {
            if was_expanded && self.has_edge_key(node_idx, key) {
                continue;
            }
            let ei = self.edges.len() as i32;
            self.edges.push(SoEdge {
                key,
                action_idx: rep_a,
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
        let (leaf_node, actor, term_opt) = self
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
                &mut dummy_stats,
            )
            .expect("skip_in_flight_expand=false never skips");
        (leaf_node, det_game, actor, term_opt)
    }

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
        stats: &mut SearchStats,
    ) -> Option<(Option<usize>, u8, Option<f32>)> {
        path.clear();
        let root_actor = self.nodes[0].actor;
        let root_act_idx = self.edges[root_edge_idx].action_idx as usize;
        self.edges[root_edge_idx].avail_count += 1;
        path.push((0, root_edge_idx));

        let pre_rng = det_game.state.rng;
        let pre_pile_len = det_game.state.players[(root_actor & 1) as usize].pile.len();
        if let Some(act) =
            Action::from_index(root_act_idx, det_game.state.waiting.is_choose_active())
        {
            det_game.step_rl(reg, act);
        }
        let mut cur_bits = advance_interior_forced_and_reroll(reg, det_game);
        let root_step_stoch = det_game.state.rng != pre_rng
            || det_game.state.players[(root_actor & 1) as usize].pile.len() != pre_pile_len;

        if det_game.state.is_terminal() {
            let tv = terminal_val_for(&det_game.state, root_actor);
            return Some((None, root_actor, Some(tv)));
        }

        let next_actor = det_game.state.current_actor().unwrap_or(0);
        if mg_round_cutoff && root_round >= 1 && det_game.state.round > root_round {
            return Some((None, next_actor, None));
        }

        let okey = outcome_bucket_key(&det_game.state);
        let (rkey, child_pid) = child_route_key_stoch(
            okey,
            next_actor,
            root_actor,
            SHARED_PARTICLE,
            particle_id,
            !resample_rng_per_wave && root_step_stoch,
        );
        let (mut cur, created) =
            self.get_or_insert_child(root_edge_idx, rkey, next_actor, child_pid);
        if created {
            return Some((Some(cur), next_actor, None));
        }

        let na_active = na_st_mpc_rho.is_finite() && na_st_mpc_rho > 0.0;
        let mut na_deltas = [0.0f32; ACTION_SPACE_SIZE];
        let mut legal_reps = [(SemanticMoveKey(0), 0u8); ACTION_SPACE_SIZE];
        // Depth >= 1: SO-ISMCTS availability-weighted PUCT over semantic edges legal in THIS world
        for _ in 0..48 {
            let cur_actor = det_game.state.current_actor().unwrap_or(0);
            let cur_pid = self.nodes[cur].particle_id;
            let n_expanded = self.nodes[cur].expanded;
            if !n_expanded {
                if self.nodes[cur].actor != cur_actor {
                    return Some((None, cur_actor, None));
                }
                if skip_in_flight_expand && self.nodes[cur].in_flight_expand {
                    for &(_, ei) in path.iter() {
                        self.edges[ei].avail_count = self.edges[ei].avail_count.saturating_sub(1);
                    }
                    return None;
                }
                self.nodes[cur].in_flight_expand = true;
                return Some((Some(cur), cur_actor, None));
            }
            if self.nodes[cur].actor != cur_actor {
                return Some((None, cur_actor, None));
            }

            if cur_bits == 0 {
                return Some((None, cur_actor, Some(0.0)));
            }
            let is_opp_node = cur_actor != root_actor;
            let n_reps = build_legal_semantic_reps(
                reg,
                &det_game.state,
                cur_bits,
                is_opp_node,
                &mut legal_reps,
            );
            // Single-pass edge walk to match legal semantic moves, bump `avail_count`, and
            // lazily append any unseen keys (should stay 0 on deterministic coherent particles).
            let mut matched = [-1i32; ACTION_SPACE_SIZE];
            let mut legal_avail_total = 0u32;
            let mut existing_legal_prior_sum = 0.0f32;
            let mut n_existing_legal = 0u32;
            let mut e_cursor = self.nodes[cur].first_edge;
            while e_cursor >= 0 {
                let ei = e_cursor as usize;
                let edge = &mut self.edges[ei];
                if let Some(r) = legal_reps[..n_reps]
                    .iter()
                    .position(|&(k, _)| k == edge.key)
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
            for (r, &(key, rep_a)) in legal_reps[..n_reps].iter().enumerate() {
                if matched[r] < 0 {
                    let edge_unseen_prior = if is_opp_node {
                        if key == OPP_TUNE_COLLAPSED_KEY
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
            let fpu = (self.nodes[cur].eval_value - FPU_REDUCTION).clamp(-1.0, 1.0);
            let sqrt_n = ((legal_avail_total + 1) as f32).sqrt();

            let mut best_edge: Option<(usize, usize)> = None; // (edge_idx, representative legal action_idx)
            let mut best_score = f32::NEG_INFINITY;
            let mut rpo_used = false;
            if rpo_mcts && n_reps >= 2 {
                let mut q_arr = [0.0f32; ACTION_SPACE_SIZE];
                let mut p_arr = [0.0f32; ACTION_SPACE_SIZE];
                let mut pi_star = [0.0f32; ACTION_SPACE_SIZE];
                let mut eff_arr = [0u32; ACTION_SPACE_SIZE];
                let mut avail_arr = [1.0f32; ACTION_SPACE_SIZE];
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
                    for (r, &(_, rep_act)) in legal_reps[..n_reps].iter().enumerate() {
                        let ei = matched[r] as usize;
                        let edge = &self.edges[ei];
                        let score = pi_star[r] * avail_arr[r] - (eff_arr[r] as f32) / denom;
                        if score > best_score {
                            best_score = score;
                            let chosen_act = if is_opp_node
                                && edge.key == OPP_TUNE_COLLAPSED_KEY
                                && (IDX_TUNE_BASE..IDX_DECLARE_END)
                                    .contains(&(edge.action_idx as usize))
                                && ((cur_bits >> edge.action_idx) & 1) != 0
                            {
                                edge.action_idx as usize
                            } else {
                                rep_act as usize
                            };
                            best_edge = Some((ei, chosen_act));
                        }
                    }
                }
            }
            if !rpo_used {
                for (r, &(_, rep_act)) in legal_reps[..n_reps].iter().enumerate() {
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
                        // For collapsed opp tuning, play the highest-prior legal tuning action if still legal.
                        let chosen_act = if is_opp_node
                            && edge.key == OPP_TUNE_COLLAPSED_KEY
                            && (IDX_TUNE_BASE..IDX_DECLARE_END)
                                .contains(&(edge.action_idx as usize))
                            && ((cur_bits >> edge.action_idx) & 1) != 0
                        {
                            edge.action_idx as usize
                        } else {
                            rep_act as usize
                        };
                        best_edge = Some((ei, chosen_act));
                    }
                }
            }

            let Some((chosen_edge, act_idx)) = best_edge else {
                return Some((None, cur_actor, None));
            };

            path.push((cur, chosen_edge));
            let inner_pre_rng = det_game.state.rng;
            let inner_pre_pile_len = det_game.state.players[(root_actor & 1) as usize].pile.len();
            if let Some(act) =
                Action::from_index(act_idx, det_game.state.waiting.is_choose_active())
            {
                det_game.step_rl(reg, act);
            }
            cur_bits = advance_interior_forced_and_reroll(reg, det_game);
            let inner_step_stoch = det_game.state.rng != inner_pre_rng
                || det_game.state.players[(root_actor & 1) as usize].pile.len()
                    != inner_pre_pile_len;

            if det_game.state.is_terminal() {
                let tv = terminal_val_for(&det_game.state, cur_actor);
                return Some((None, cur_actor, Some(tv)));
            }

            let next_actor = det_game.state.current_actor().unwrap_or(0);
            if mg_round_cutoff && root_round >= 1 && det_game.state.round > root_round {
                return Some((None, next_actor, None));
            }

            let okey = outcome_bucket_key(&det_game.state);
            let (rkey, child_pid) = child_route_key_stoch(
                okey,
                next_actor,
                root_actor,
                cur_pid,
                particle_id,
                !resample_rng_per_wave && inner_step_stoch,
            );
            let (child_idx, created) =
                self.get_or_insert_child(chosen_edge, rkey, next_actor, child_pid);
            if created {
                return Some((Some(child_idx), next_actor, None));
            }
            cur = child_idx;
        }

        let actor = det_game.state.current_actor().unwrap_or(0);
        Some((None, actor, None))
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
        let mut act_cnt = 0i32;
        let mut pairs = 0i32;
        let mut junk_singletons = 0i32;
        for e in 1..=7usize {
            if (keep_mask & (1u8 << (e - 1))) != 0 {
                let c = i32::from(obs_dice.count(DiceKind::from_u8(e as u8)));
                if e == active_elem {
                    act_cnt += c;
                } else {
                    pairs += c / 2;
                    junk_singletons += c % 2;
                }
            }
        }
        // Favor Omni > active element > pairs, penalizing kept off-element singletons.
        let score = omni * 100 + act_cnt * 24 + pairs * 12 - junk_singletons * 4;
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
fn hash_mix_priv(mut h: u64, priv_vec: &[f32; PRIVILEGED_DIM]) -> u64 {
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
            false,
            0.0,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_options(
        reg: &RegistryV2,
        game: &GameV2,
        observer: u8,
        evidence: Option<&OppDeckEvidence>,
        opp_burst_tilt: f32,
        weight_opp_templates: bool,
        mps_prior_weight: f32,
        mps_prior_path: Option<&str>,
    ) -> Self {
        let opp = ((observer & 1) ^ 1) as usize;
        let p_opp = &game.state.players[opp];

        let mut team_char_ids = [0u32; 3];
        let mut elem_counts = [0u8; 8];
        let mut weapon_mask = 0u64;
        let mut team_tags = [0u64; 3];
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
        let mut posterior = crate::opp_card_prior::OppDeckPosterior::from_evidence_with_options(
            team_char_ids,
            &seen_oid_pairs,
            legend_already_seen,
            opp_burst_tilt,
            weight_opp_templates,
        );
        let clamped_mps_w = if mps_prior_weight.is_finite() {
            mps_prior_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if clamped_mps_w > 0.0
            && let Some(cached_mps) = crate::mps_prior::load_cached_mps_prior(mps_prior_path)
        {
            posterior.attach_mps_prior(team_char_ids, &cached_mps, clamped_mps_w);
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
    rng: &mut MinStdRng,
) -> GameV2 {
    let mut det = *game;
    let me = (observer & 1) as usize;
    let opp = me ^ 1;
    // Always reseed RNG per determinization so rerolls, future rolls, and random draws vary across worlds.
    det.state.rng = RngV2::new_exact(rng.next_u32().max(1));

    // 1. Sample opponent dice from Belief Head `[0..8]` (trained against `count * 0.25`) while conserving total dice count.
    //    Under ST-IBI (`blind_opp_deck`), pin `min_known_dice` FIRST (cleared safely if sum > total_dice)
    //    and sample only the remaining `total_dice - pinned_total` dice.
    let mut total_dice = det.state.players[opp].dice.total();
    if det.state.phase == PhaseKind::Roll
        && matches!(det.state.waiting, WaitingV2::RerollDice { .. })
    {
        total_dice = 8;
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
            let coherent_oids = pool.posterior.sample_coherent_deck_with_belief(
                initial_cap,
                weighted_slots,
                &pool.avail_idx,
                hand_bw,
                forbid_unpinned_legend || pool.legend_already_seen,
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

        let mut k = 0usize;
        for (slot, hc) in p_opp.hands.as_mut_slice().iter_mut().enumerate() {
            let (didx, is_extra, is_rev) = if let Some(pi) = pinned_slot[slot] {
                let (_, ref cands, is_non_initial, is_revealed_pin) = pool.known_hand_slots[pi];
                let d = cands[rng.next_bound(cands.len())];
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

        // Replace opponent `initial_pile_defs` strictly with seen + sampled initial cards (zero leak!).
        p_opp.initial_pile_defs.clear();
        for &(didx, cnt) in &pool.seen_defs {
            for _ in 0..cnt {
                if p_opp.initial_pile_defs.len() >= MAX_INITIAL_PILE {
                    break;
                }
                p_opp.initial_pile_defs.push(didx);
            }
        }
        for &(didx, is_extra) in &sampled {
            if !is_extra && p_opp.initial_pile_defs.len() < MAX_INITIAL_PILE {
                p_opp.initial_pile_defs.push(didx);
            }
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
            hand_attached[i] = has_att;
            if !has_att {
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
    if n > ACTION_SPACE_SIZE {
        return false;
    }
    let mut active_idx = [0usize; ACTION_SPACE_SIZE];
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

/// Root Quantal `ε`-Pooling: among visited finalists (`visits > 0`) within `best_q - eps`,
/// deterministically sample one action using quantal weights `exp((q - best_q) / (eps * 0.5))`
/// keyed by `(seed, root_state_hash)`. Returns `None` when disabled or `< 2` finalists qualify.
pub(crate) fn select_quantal_eps_pool_action(
    finalists: &[(usize, f32, u32)],
    quantal_eps_pool: f32,
    seed: u32,
    root_state_hash: u64,
) -> Option<(usize, f32)> {
    if !quantal_eps_pool.is_finite() || quantal_eps_pool <= 0.0 || finalists.len() < 2 {
        return None;
    }
    let mut visited: [(usize, f32); ACTION_SPACE_SIZE] = [(0, 0.0); ACTION_SPACE_SIZE];
    let mut n_vis = 0usize;
    let mut best_q = f32::NEG_INFINITY;
    for &(a, q, v) in finalists {
        if v > 0 && q.is_finite() && n_vis < ACTION_SPACE_SIZE {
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
    let mut pool: [(usize, f32); ACTION_SPACE_SIZE] = [(0, 0.0); ACTION_SPACE_SIZE];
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
    let mut weights = [0.0f64; ACTION_SPACE_SIZE];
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

fn paired_crn_diff_std(
    pq_sum: &[f64],
    pq_cnt: &[u32],
    k_particles: usize,
    n_root_edges: usize,
    ei_a: usize,
    ei_b: usize,
) -> Option<f32> {
    if k_particles == 0 || ei_a >= n_root_edges || ei_b >= n_root_edges || ei_a == ei_b {
        return None;
    }
    let off_a = ei_a * k_particles;
    let off_b = ei_b * k_particles;
    let mut n = 0u32;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    for p in 0..k_particles {
        let ca = pq_cnt[off_a + p];
        let cb = pq_cnt[off_b + p];
        if ca == 0 || cb == 0 {
            continue;
        }
        let d = pq_sum[off_a + p] / (ca as f64) - pq_sum[off_b + p] / (cb as f64);
        n += 1;
        let delta = d - mean;
        mean += delta / (n as f64);
        m2 += delta * (d - mean);
    }
    (n >= 6).then(|| (m2 / (n as f64)).max(0.0).sqrt() as f32)
}

/// Decide whether to trigger an early stop during Sequential Halving.
/// When `adaptive_budget` is `false`, preserves the exact legacy `early_high_conf` /
/// `early_blowout` rules. When `true`, suppresses `early_high_conf` under high paired-CRN
/// inter-world disagreement (`std > 0.28`) and allows `early_low_var` under low variance (`std < 0.12`,
/// requiring `>= 128` visits to align with the intra-phase `cand_done >= 128` check cadence).
fn adaptive_early_stop_reason(
    best_v: u32,
    second_v: u32,
    q_gap: f32,
    p_max: f32,
    best_matches_top_prior: bool,
    cur_paired_q_std: Option<f32>,
    adaptive_budget: bool,
) -> Option<&'static str> {
    let blowout = best_v >= 256 && second_v >= 256 && q_gap > 0.40;
    if !adaptive_budget {
        let high_conf = best_v >= 128
            && second_v >= 128
            && q_gap > 0.25
            && p_max > 0.92
            && best_matches_top_prior;
        return if high_conf {
            Some("early_high_conf")
        } else if blowout {
            Some("early_blowout")
        } else {
            None
        };
    }
    let high_var = cur_paired_q_std.is_some_and(|s| s > 0.28);
    let low_var = cur_paired_q_std.is_some_and(|s| s < 0.12);
    let high_conf = !high_var
        && best_v >= 128
        && second_v >= 128
        && q_gap > 0.25
        && p_max > 0.92
        && best_matches_top_prior;
    let early_low_var =
        low_var && best_v >= 128 && second_v >= 128 && q_gap > 0.22 && best_matches_top_prior;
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
/// that keep the exact same sorted `def_idx` multiset (e.g. duplicate opening-hand cards),
/// retaining the highest-logit representative and aggregating log-prob (LSE) and edge prior mass.
fn dedup_mulligan_candidates(
    game: &GameV2,
    observer: u8,
    root_lp: &mut [f32; ACTION_SPACE_SIZE],
    tree: &mut SoTree,
    candidates: &mut Vec<(usize, usize)>,
) {
    let hand = game.state.players[(observer & 1) as usize].hands.as_slice();
    let hlen = hand.len().min(5);
    let mut groups: BTreeMap<[DefIdx; 5], Vec<(usize, usize)>> = BTreeMap::new();
    let mut kept: Vec<(usize, usize)> = Vec::with_capacity(candidates.len());

    for &(a, ei) in candidates.iter() {
        if (IDX_MULLIGAN_BASE..IDX_REROLL_BASE).contains(&a) {
            let mask = (a - IDX_MULLIGAN_BASE) as u8;
            let mut key = [INVALID_DEF; 5];
            let mut k = 0usize;
            for (i, hc) in hand[..hlen].iter().enumerate() {
                if ((mask >> i) & 1) == 0 {
                    key[k] = hc.def_idx;
                    k += 1;
                }
            }
            key[..k].sort_unstable();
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
pub(crate) fn pub_infoset_hash(reg: &RegistryV2, state: &GameStateV2, observer: u8) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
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
                | (u64::from(ext.disposed_support_count[pi]) << 32),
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
        if pi == me {
            mix(&mut h, ext.non_initial_played[pi].len() as u64);
            for &d in ext.non_initial_played[pi].as_slice() {
                mix(&mut h, u64::from(d));
            }
        }
        mix(&mut h, ext.card_played[pi].len() as u64);
        for &d in ext.card_played[pi].as_slice() {
            mix(&mut h, u64::from(d));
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
            mix(
                &mut h,
                (ch.energy as u64)
                    ^ ((ch.max_energy as u64) << 8)
                    ^ (u64::from(ch.alive) << 16)
                    ^ ((ch.aura as u64) << 24),
            );
            for &v in &ch.extra_vars {
                mix(&mut h, v as u64);
            }
            mix(&mut h, ch.entities.len() as u64);
            for ent in ch.entities.as_slice() {
                mix(&mut h, u64::from(ent.def_idx));
                let vis = visible_var_value(&reg.entities[usize::from(ent.def_idx)], &ent.vars);
                mix(&mut h, vis as u64);
            }
        }
        mix(&mut h, p.combat_statuses.len() as u64);
        for cs in p.combat_statuses.as_slice() {
            mix(&mut h, u64::from(cs.def_idx));
            let vis = visible_var_value(&reg.entities[usize::from(cs.def_idx)], &cs.vars);
            mix(&mut h, vis as u64);
        }
        mix(&mut h, p.summons.len() as u64);
        for sm in p.summons.as_slice() {
            mix(&mut h, u64::from(sm.def_idx));
            let vis = visible_var_value(&reg.entities[usize::from(sm.def_idx)], &sm.vars);
            mix(&mut h, vis as u64);
        }
        mix(&mut h, p.supports.len() as u64);
        for sp in p.supports.as_slice() {
            mix(&mut h, u64::from(sp.def_idx));
            let vis = visible_var_value(&reg.entities[usize::from(sp.def_idx)], &sp.vars);
            mix(&mut h, vis as u64);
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
fn hash_lethal_state(state: &GameStateV2, observer: u8) -> u64 {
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
                | (u64::from(ext.disposed_support_count[pi]) << 32),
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
            mix(
                &mut h,
                (ch.energy as u64)
                    ^ ((ch.max_energy as u64) << 8)
                    ^ (u64::from(ch.alive) << 16)
                    ^ ((ch.aura as u64) << 24),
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
) -> Option<(u8, u64, u8, bool)> {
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
fn verify_rng_invariant_1ply_win(
    reg: &RegistryV2,
    base: &GameV2,
    act: Action,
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
        probe.step_rl(reg, act);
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
    fn solve_choose_active(
        &mut self,
        cur_sp: Option<usize>,
        chooser: u8,
        rem_depth: usize,
        p0_pile: usize,
        p1_pile: usize,
        rng_before: RngV2,
    ) -> bool {
        if self.nodes_left == 0 || Instant::now() >= self.time_cap {
            self.aborted = true;
            return false;
        }
        let cb = self.get_game(cur_sp).legal_action_bits(self.reg);
        if cb == 0 {
            return false;
        }
        let is_opp = chooser != self.observer;
        let mut local_hit_depth = false;
        let mut scan = cb;
        while scan != 0 {
            let c_idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if self.nodes_left == 0 || Instant::now() >= self.time_cap {
                self.aborted = true;
                return false;
            }
            let Some(ca) = Action::from_index(c_idx, true) else {
                if is_opp {
                    self.hit_depth_limit |= local_hit_depth;
                    return false;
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
                    return false;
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
                            self.observer,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        ));
                if is_opp && !win_ok {
                    self.hit_depth_limit |= local_hit_depth;
                    return false;
                }
                if !is_opp && win_ok {
                    return true;
                }
                continue;
            }
            if nrng != rng_before {
                if is_opp {
                    self.hit_depth_limit |= local_hit_depth;
                    return false;
                }
                continue;
            }
            let wins = if let WaitingV2::ChooseActive { who, .. } = waiting {
                self.hit_depth_limit = false;
                let w = self.solve_choose_active(
                    Some(next_sp),
                    who,
                    rem_depth,
                    p0_pile,
                    p1_pile,
                    rng_before,
                );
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
                return false;
            }
            if !is_opp && wins {
                return true;
            }
        }
        self.hit_depth_limit |= local_hit_depth;
        is_opp
    }

    fn solve_action(
        &mut self,
        cur_sp: Option<usize>,
        rem_depth: usize,
        is_root: bool,
        prev_pure_tune: Option<(DefIdx, u16)>,
    ) -> Option<usize> {
        if rem_depth == 0 {
            self.hit_depth_limit = true;
            return None;
        }
        if self.nodes_left == 0 || Instant::now() >= self.time_cap {
            self.aborted = true;
            return None;
        }
        let state_hash = if !is_root {
            let h = hash_lethal_state(&self.get_game(cur_sp).state, self.observer);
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
            )
        };

        // Per-action tuple: (action_idx, sort_key, pure_tune_card_opt)
        type LethalActEntry = (usize, (u8, u16, u16), Option<(DefIdx, u16)>);
        let mut acts: [LethalActEntry; ACTION_SPACE_SIZE] =
            [(0, (0, 0, 0), None); ACTION_SPACE_SIZE];
        let mut n_acts = 0usize;
        // Deduplicate identical unattached hand-card defs at the same node (same kind, target_slot, def, not_initial, vars).
        let mut seen_unatt: [(u8, u8, DefIdx, bool, [i32; 4]); ACTION_SPACE_SIZE] =
            [(0, 0, 0, false, [0; 4]); ACTION_SPACE_SIZE];
        let mut n_seen_unatt = 0usize;
        // Collect tune candidates sorted by `(def_idx, uid)` BEFORE `seen_fodder` deduplication so
        // every fodder class always selects its minimum `(def_idx, uid)` representative, keeping
        // consecutive pure-tune POR (`>= prev`) 100% monotone and sound.
        let mut tune_cands: [(usize, DefIdx, u16, usize); MAX_HANDS] = [(0, 0, 0, 0); MAX_HANDS];
        let mut n_tune_cands = 0usize;
        let mut seen_fodder: [(u8, u64, u8, bool); MAX_HANDS] = [(0, 0, 0, false); MAX_HANDS];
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
                            let sig = (0u8, tslot, hc.def_idx, hc.not_initial, hc.vars);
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
                            let not_full = u16::from(ch.energy < ch.max_energy);
                            let not_active = u16::from(ch.uid != p_me.active_char_uid);
                            let inv_e = 15u16.saturating_sub(ch.energy.clamp(0, 15) as u16);
                            (not_full << 5) | (not_active << 4) | inv_e
                        } else {
                            0u16
                        };
                        sort_key = (prio, t_prio, idx as u16);
                    }
                }

                acts[n_acts] = (idx, sort_key, None);
                n_acts += 1;
            }

            tune_cands[..n_tune_cands].sort_unstable_by_key(|&(_, d, u, _)| (d, u));
            for &(idx, def_idx, uid_raw, hi) in &tune_cands[..n_tune_cands] {
                let hc = &p_me.hands.as_slice()[hi];
                if SemanticMoveKey::hand_card_att_sig(p_me, hc.uid) == 0 {
                    let sig = (1u8, 0u8, hc.def_idx, hc.not_initial, hc.vars);
                    if seen_unatt[..n_seen_unatt].contains(&sig) {
                        continue;
                    }
                    if n_seen_unatt < ACTION_SPACE_SIZE {
                        seen_unatt[n_seen_unatt] = sig;
                        n_seen_unatt += 1;
                    }
                }
                let prio = lethal_dfs_priority(idx);
                let mut sort_key = (prio, def_idx, uid_raw);
                let mut pure_tune_meta: Option<(DefIdx, u16)> = None;
                if !board_has_tune_listener && is_pure_tune_card(self.reg, p_me, hc) {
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
                    // Permanently unplayable pure-tune fodder of identical `(kind, non-weapon tags, cost, not_initial)`
                    // is 100% interchangeable; since `tune_cands` is sorted by `(def_idx, uid)`,
                    // the first seen card in each class is always the minimum `(def_idx, uid)`.
                    if let Some(fkey) = perm_fodder_fudge_key(self.reg, p_me, hc) {
                        if seen_fodder[..n_seen_fodder].contains(&fkey) {
                            continue;
                        }
                        if n_seen_fodder < MAX_HANDS {
                            seen_fodder[n_seen_fodder] = fkey;
                            n_seen_fodder += 1;
                        }
                    }
                    sort_key = (prio, def_idx, uid_raw);
                    pure_tune_meta = Some((def_idx, uid_raw));
                }
                acts[n_acts] = (idx, sort_key, pure_tune_meta);
                n_acts += 1;
            }
        }
        acts[..n_acts].sort_unstable_by_key(|&(_, sk, _)| sk);

        let aborted_before = self.aborted;
        let depth_hit_before = self.hit_depth_limit;
        let mut sub_aborted = false;
        let mut sub_hit_depth_limit = local_hit_depth_limit;

        for &(idx, _, pure_tune_meta) in &acts[..n_acts] {
            if self.nodes_left == 0 || Instant::now() >= self.time_cap {
                self.aborted = true;
                return None;
            }
            let Some(act) = Action::from_index(idx, is_choose) else {
                continue;
            };
            self.nodes_left -= 1;
            let next_sp = self.clone_into_next(cur_sp);
            let _ = self.scratch[next_sp].step_rl(self.reg, act);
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
                            self.observer,
                            p0_pile,
                            p1_pile,
                            rng_before,
                        ))
                {
                    self.aborted = aborted_before;
                    self.hit_depth_limit = depth_hit_before;
                    return Some(idx);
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
                    let w = self.solve_choose_active(
                        Some(next_sp),
                        who,
                        rem_depth - 1,
                        p0_pile,
                        p1_pile,
                        rng_before,
                    );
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
                return Some(idx);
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

/// Zero-MCTS tactical wrapper around a raw policy distribution (`log_probs`):
/// runs exact 6-ply Lethal DFS first, then `min_known_dice`-only endgame `def_guard`
/// over the top-4 policy candidates before falling back to raw argmax.
pub fn choose_raw_tactical_action(
    reg: &RegistryV2,
    game: &GameV2,
    actor: u8,
    mask_bits: u128,
    log_probs: &[f32],
) -> (usize, bool) {
    if mask_bits.count_ones() <= 1 {
        return (mask_bits.trailing_zeros() as usize, false);
    }
    if let Some(lethal_idx) = iterative_deepening_lethal_dfs(reg, game, actor, mask_bits, None) {
        return (lethal_idx, true);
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
        return (IDX_DECLARE_END, false);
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
            None,
        );
        if verdicts.first() == Some(&DefGuardVerdict::OppLethal)
            && let Some(safe_pos) = verdicts
                .iter()
                .position(|&v| v != DefGuardVerdict::OppLethal)
        {
            return (top4[safe_pos].0, true);
        }
    }
    (top_idx, false)
}

/// Bounded iterative-deepening lethal DFS (`depth 1..=9`, Dynamic POR + CDCL proof-depth TT, max 1024 nodes, hard 10 ms cap).
/// Supports `ElementalTuning`/`Switch` reachability, `DeclareEnd` end-phase summon kills when
/// `opp.declared_end == true`, and universal quantification (`∀` alive opponent standbys) on
/// `WaitingV2::ChooseActive`. Zero RNG/draw/hidden-info peeking.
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
fn iterative_deepening_lethal_dfs_bounded(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_bits: u128,
    deadline: Option<Instant>,
    max_depth: usize,
    max_nodes: usize,
    time_cap_ms: u64,
) -> Option<usize> {
    if !matches!(game.state.waiting, WaitingV2::Action { who } if who == observer) {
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
        if let Some(action_idx) = ctx.solve_action(None, depth, true, None) {
            return Some(action_idx);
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
    if max_depth == 0 || time_cap_ms == 0 {
        return None;
    }
    if !matches!(game.state.waiting, WaitingV2::Action { who } if who == observer) {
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
        if let Some(act) = iterative_deepening_lethal_dfs_bounded(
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
            first_action = Some(act);
            break;
        }
    }
    let d_found = proven_depth?;
    let mut pv = Vec::with_capacity(d_found);
    let mut cur = *game;
    let mut cur_act = first_action?;
    let mut rem_depth = d_found;
    loop {
        pv.push(cur_act);
        let action = Action::from_index(cur_act, cur.state.waiting.is_choose_active())?;
        let _ = cur.step_rl(reg, action);
        if cur.state.winner == observer {
            break;
        }
        rem_depth = rem_depth.saturating_sub(1);
        if rem_depth == 0 || Instant::now() >= shared_deadline {
            break;
        }
        if !matches!(cur.state.waiting, WaitingV2::Action { who } if who == observer) {
            break;
        }
        let next_bits = cur.legal_action_bits(reg);
        if next_bits == 0 {
            break;
        }
        match iterative_deepening_lethal_dfs_bounded(
            reg,
            &cur,
            observer,
            next_bits,
            Some(shared_deadline),
            rem_depth,
            max_nodes,
            time_cap_ms,
        ) {
            Some(next_act) => cur_act = next_act,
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
    _root_belief: &[f32; PRIVILEGED_DIM],
    candidates: &[(usize, usize)],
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
        let opp_dice_total = probe.state.players[opp as usize].dice.total();
        probe.state.players[opp as usize].hands.clear();
        probe.state.players[opp as usize].pile.clear();
        probe.state.players[opp as usize].initial_pile_defs.clear();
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
        if let Some(ev) = opp_evidence {
            // Only inject strictly unambiguous (single-candidate) publicly known hand cards.
            for &(_, ref ids, is_non_initial) in &ev.known_hand_slots {
                if ids.len() == 1
                    && let Some(didx) = reg.find_entity(ids[0])
                    && probe.state.players[opp as usize].hands.len() < MAX_HANDS
                {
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
        }
        probe.state.players[opp as usize].invalidate_listen();

        let Some(act) = Action::from_index(action_idx, false) else {
            verdicts[ci] = DefGuardVerdict::Unchecked(UncheckedReason::InvalidAction);
            continue;
        };
        probe.step_rl(reg, act);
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
    pub visits: u32,
    pub q: f32,
    pub prior: f32,
    pub pv_actors: [u8; MAX_PV_LEN],
    pub pv_actions: [u8; MAX_PV_LEN],
    pub pv_len: u8,
}

fn extract_pv(tree: &SoTree, root_edge_idx: usize) -> ([u8; MAX_PV_LEN], [u8; MAX_PV_LEN], u8) {
    let mut actors = [0u8; MAX_PV_LEN];
    let mut actions = [0u8; MAX_PV_LEN];
    let mut len = 0usize;
    let mut node_i = tree.best_child_for_pv(root_edge_idx);
    while len < MAX_PV_LEN && node_i >= 0 {
        let node = &tree.nodes[node_i as usize];
        if !node.expanded {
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
        len += 1;
        node_i = tree.best_child_for_pv(be_idx);
    }
    (actors, actions, len as u8)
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
        }
    }
}

/// Detailed decision metadata returned by `belief_puct_search_detailed`.
#[derive(Clone, Copy, Debug)]
pub struct SearchDecision {
    pub action_idx: usize,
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
    mut cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
    cache: Option<&mut MatchEvalCache>,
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
        cache,
    )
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
    exit_c_scale: Option<f32>,
) -> (SearchDecision, Option<SearchExitTarget>) {
    let mut root_bits = game.legal_action_bits(reg);
    if let Some(mb) = root_mask_bits {
        let inter = root_bits & mb;
        if inter == 0 {
            let decision = SearchDecision {
                action_idx: IDX_DECLARE_END,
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
    if legal_count == 1 {
        let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
        top_candidates[0] = SearchCandidate {
            action_idx: first_legal,
            visits: 0,
            q: 0.0,
            prior: 1.0,
            ..SearchCandidate::default()
        };
        let decision = SearchDecision {
            action_idx: first_legal,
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
    // 1. Bounded iterative-deepening lethal DFS (`depth 1..=9`, Dynamic POR + CDCL proof-depth TT, max 1024 nodes, hard 10 ms cap)
    //    covering Tune/Switch reachability, DeclareEnd summon kills (when opp declared end), and ∀ ChooseActive.
    let lethal_depth = cfg.max_lethal_depth.min(LETHAL_DFS_MAX_DEPTH);
    if lethal_depth > 0
        && let Some(lethal_idx) = iterative_deepening_lethal_dfs_bounded(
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
            visits: 0,
            q: 1.0,
            prior: 1.0,
            ..SearchCandidate::default()
        };
        let decision = SearchDecision {
            action_idx: lethal_idx,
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

    // Build opponent rules-legal card pool ONCE per root decision when `blind_opp_deck` is enabled.
    let mut opp_pool = cfg.blind_opp_deck.then(|| {
        OppLegalCardPool::build_with_options(
            reg,
            game,
            observer,
            evidence,
            cfg.opp_burst_tilt,
            cfg.weight_opp_templates,
            cfg.mps_prior_weight,
            cfg.mps_prior_path.as_deref(),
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
    }

    let is_mulligan = matches!(game.state.waiting, WaitingV2::SwitchHands { .. });
    let is_reroll = matches!(game.state.waiting, WaitingV2::RerollDice { .. });
    let is_init_active = matches!(
        game.state.waiting,
        WaitingV2::ChooseActive { is_init: true, .. }
    );
    let is_stochastic_root = is_mulligan || is_reroll;
    let raw_budget = (cfg.num_worlds.max(1) * cfg.sims_per_world.max(1)).max(2);
    let mut total_budget = if is_stochastic_root {
        raw_budget.min(1024)
    } else if is_init_active {
        raw_budget.min(1536)
    } else {
        raw_budget
    };
    let mut rng = MinStdRng::new(seed.max(1));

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
    let mut rpc_unique_evals: usize = 0;
    let mut root_lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    let raw_root_lp: [f32; ACTION_SPACE_SIZE];
    let mut root_belief = [0.0f32; PRIVILEGED_DIM];
    let root_v_pub: f32;
    let root_obs_hash: u64;
    {
        let r_bits = encode_actor_f32_mask(
            reg,
            game,
            &mut tmp_obs,
            &mut tmp_tok,
            &mut tmp_eq,
            &mut tmp_mask,
        );
        let r_hash = hash_public_obs(&tmp_obs, &tmp_tok, &tmp_eq, r_bits);
        root_obs_hash = r_hash;
        let t_gpu0 = Instant::now();
        let pvec = eval.eval_root_with_belief(&tmp_obs, &tmp_tok, &tmp_eq, &tmp_mask);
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

    // Initialize shared SO-ISMCTS tree & expand root semantically (summing duplicate unattached cards).
    let mut tree = SoTree::new(observer, total_budget + 8);
    tree.expand_node(
        0,
        observer,
        reg,
        &game.state,
        &root_lp,
        root_bits,
        root_v_pub,
    );
    // Keep `root_lp` aligned with aggregated log-probs across duplicate semantic groups for halving/sorting.
    {
        let mut ei = tree.nodes[0].first_edge;
        let mut scan_lps = [0.0f32; ACTION_SPACE_SIZE];
        while ei >= 0 {
            let e = &tree.edges[ei as usize];
            let mut n_lp = 0usize;
            let mut scan = root_bits;
            while scan != 0 {
                let a = scan.trailing_zeros() as usize;
                scan &= scan - 1;
                if SemanticMoveKey::from_state_action(reg, &game.state, a) == e.key {
                    scan_lps[n_lp] = if root_lp[a].is_finite() {
                        root_lp[a]
                    } else {
                        f32::NEG_INFINITY
                    };
                    n_lp += 1;
                }
            }
            if n_lp > 1 {
                root_lp[e.action_idx as usize] = log_sum_exp(&scan_lps[..n_lp]);
            }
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
    } else if matches!(game.state.waiting, WaitingV2::SwitchHands { .. }) {
        dedup_mulligan_candidates(game, observer, &mut root_lp, &mut tree, &mut candidates);
    }
    if candidates.len() == 1 {
        let (only_a, only_ei) = candidates[0];
        let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
        top_candidates[0] = SearchCandidate {
            action_idx: only_a,
            visits: 0,
            q: root_v_pub,
            prior: tree.edges[only_ei].prior,
            ..SearchCandidate::default()
        };
        stats.stop_reason = "single_cand";
        stats.root_top1_p = 1.0;
        let decision = SearchDecision {
            action_idx: only_a,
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
    candidates.sort_by(|&(a1, _), &(a2, _)| {
        let l1 = if root_lp[a1].is_finite() {
            root_lp[a1]
        } else {
            f32::NEG_INFINITY
        };
        let l2 = if root_lp[a2].is_finite() {
            root_lp[a2]
        } else {
            f32::NEG_INFINITY
        };
        l2.total_cmp(&l1).then_with(|| a1.cmp(&a2))
    });
    let prior_floor: f32 = if is_stochastic_root {
        0.022
    } else if is_init_active {
        0.010
    } else {
        0.006
    };
    if is_stochastic_root {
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
        let min_prob = if is_mulligan { 0.02 } else { 0.025 };
        let max_m =
            (if is_mulligan { 4usize } else { 6usize }).min(cfg.max_considered_actions.max(2));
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
                && root_lp[a].is_finite()
                && max_lp.is_finite()
            {
                (root_lp[a] - max_lp).exp() / sum_exp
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
            let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
            top_candidates[0] = SearchCandidate {
                action_idx: only_a,
                visits: 0,
                q: root_v_pub,
                prior: tree.edges[only_ei].prior,
                ..SearchCandidate::default()
            };
            stats.stop_reason = "single_cand";
            stats.root_top1_p = 1.0;
            let decision = SearchDecision {
                action_idx: only_a,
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
    } else if !is_init_active {
        // Action-root nucleus pruning: keep top-k covering 99% cumulative prob or p >= 0.005,
        // clamped to [root_min_keep.max(2), max_considered_actions].
        let keep = action_root_nucleus_keep(
            &candidates,
            &root_lp,
            cfg.max_considered_actions,
            cfg.root_min_keep,
        );
        candidates.truncate(keep);
    } else {
        let m_init = candidates.len().min(cfg.max_considered_actions.max(2));
        candidates.truncate(m_init);
    }

    // Defensive 3-ply public-board opponent-lethal guard (danger/endgame only, 1.5 ms/cand, <= 12 ms).
    // Never hard-deletes all combat actions to leave only unchecked fast actions, and never
    // short-circuits to a 0-sim `def_guard_only` return when the sole survivor is a fast action.
    let n_root_edges = tree.edges.len();
    let mut def_penalized_edges: Vec<bool> = vec![false; n_root_edges];
    if !cfg.disable_def_guard && !is_stochastic_root && !is_init_active && candidates.len() >= 2 {
        let (verdicts, checked, timed_out) = find_defensive_opp_lethal_candidates_tracked(
            reg,
            game,
            observer,
            &root_belief,
            &candidates,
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
                let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
                top_candidates[0] = SearchCandidate {
                    action_idx: only_a,
                    visits: 0,
                    q: root_v_pub,
                    prior: tree.edges[only_ei].prior,
                    ..SearchCandidate::default()
                };
                stats.stop_reason = "def_guard_only";
                let decision = SearchDecision {
                    action_idx: only_a,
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
        .map(|&(a, _)| root_lp[a])
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    // Count ALL distinct root candidates subject to OOD tail penalty (not only post-halving finalists).
    for &(a, _) in &candidates {
        let root_rel = if root_lp[a].is_finite() && root_max_lp.is_finite() {
            root_lp[a] - root_max_lp
        } else {
            -4.0
        };
        if ood_tail_penalty(root_rel, is_stochastic_root, cfg.ood_tail_threshold) < 0.0 {
            stats.ood_penalized_cnt = stats.ood_penalized_cnt.saturating_add(1);
        }
    }

    // Compute root top-1 softmax probability across candidate actions for live early stopping.
    let (top_prior_action, p_max) = {
        let mut max_lp = f32::NEG_INFINITY;
        let mut best_a = candidates.first().map_or(first_legal, |&(a, _)| a);
        for &(a, _) in &candidates {
            if root_lp[a].is_finite() && root_lp[a] > max_lp {
                max_lp = root_lp[a];
                best_a = a;
            }
        }
        let sum_exp: f32 = candidates
            .iter()
            .filter(|&&(a, _)| root_lp[a].is_finite() && max_lp.is_finite())
            .map(|&(a, _)| (root_lp[a] - max_lp).exp())
            .sum();
        let pm = if sum_exp.is_finite() && sum_exp > 0.0 {
            1.0 / sum_exp
        } else {
            0.0
        };
        let mut r_ent = 0.0f32;
        if sum_exp.is_finite() && sum_exp > 0.0 && max_lp.is_finite() {
            for &(a, _) in &candidates {
                if root_lp[a].is_finite() {
                    let p = (root_lp[a] - max_lp).exp() / sum_exp;
                    if p > 1e-6 {
                        r_ent -= p * p.ln();
                    }
                }
            }
        }
        stats.root_top1_p = pm;
        stats.root_entropy = r_ent;
        (best_a, pm)
    };
    let k_particles = cfg.num_worlds.clamp(1, MAX_PARTICLES);
    let mut pq_sum: Vec<f64> = vec![0.0; n_root_edges * k_particles];
    let mut pq_sum2: Vec<f64> = vec![0.0; n_root_edges * k_particles];
    let mut pq_cnt: Vec<u32> = vec![0u32; n_root_edges * k_particles];

    let num_phases = (candidates.len() as f32).log2().ceil().max(1.0) as usize;
    let sims_per_phase_budget = (total_budget / num_phases).max(candidates.len());

    struct PendingLeaf {
        leaf_node: Option<usize>,
        leaf_state: GameStateV2,
        leaf_actor: u8,
        root_ei: usize,
        pid: u8,
        path: Vec<(usize, usize)>,
        bits: u128,
        batch_slot: usize,
    }

    struct ToEncode {
        leaf_node: Option<usize>,
        det_idx: usize,
        leaf_actor: u8,
        root_ei: usize,
        pid: u8,
        path: Vec<(usize, usize)>,
    }

    let ood_threshold = if cfg.ood_tail_threshold.is_finite() {
        cfg.ood_tail_threshold
    } else {
        DEFAULT_OOD_TAIL_THRESHOLD
    };
    let use_opp_oracle = cfg.use_opp_oracle_leaf;

    struct EncodedLeaf {
        obs: [f32; ACTOR_OBS_DIM],
        tok: [i32; NUM_ENTITY_TOKENS],
        eq: [i32; CHAR_EQUIP_SLOTS],
        mask: [f32; ACTION_SPACE_SIZE],
        priv_vec: [f32; PRIVILEGED_DIM],
        is_opp: bool,
        bits: u128,
        hash: u64,
    }

    let mut tasks: Vec<(usize, u8, u32)> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut to_encode: Vec<ToEncode> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut pending: Vec<PendingLeaf> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_hashes: Vec<u64> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_obs = Vec::with_capacity(MAX_WAVE_LEAVES * ACTOR_OBS_DIM);
    let mut batch_tok = Vec::with_capacity(MAX_WAVE_LEAVES * NUM_ENTITY_TOKENS);
    let mut batch_eq = Vec::with_capacity(MAX_WAVE_LEAVES * CHAR_EQUIP_SLOTS);
    let mut batch_mask = Vec::with_capacity(MAX_WAVE_LEAVES * ACTION_SPACE_SIZE);
    let mut batch_priv = Vec::with_capacity(if use_opp_oracle {
        MAX_WAVE_LEAVES * PRIVILEGED_DIM
    } else {
        0
    });
    let mut batch_is_opp = Vec::with_capacity(if use_opp_oracle { MAX_WAVE_LEAVES } else { 0 });
    let mut batch_vals = Vec::with_capacity(MAX_WAVE_LEAVES);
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
    // Pre-sample persistent K coherent opponent particle worlds once per root decision.
    // Hoist weighted-slot preparation outside the loop to skip K redundant HashMap/Vec rebuilds.
    let prepped_slots = opp_pool
        .as_ref()
        .map(|pool| precompute_weighted_slots(pool, &root_belief, cfg.belief_hand_order));
    let prepped_ref = prepped_slots
        .as_ref()
        .map(|(ws, hbw)| (ws.as_slice(), hbw.as_deref()));
    let mut particles: Vec<GameV2> = Vec::with_capacity(k_particles);
    for _ in 0..k_particles {
        particles.push(sample_belief_determinization_with_prepped(
            reg,
            game,
            observer,
            &root_belief,
            opp_pool.as_ref(),
            prepped_ref,
            cfg.blind_opp_deck,
            &mut rng,
        ));
    }
    let root_round = game.state.round;
    let resample_rng_per_wave = is_stochastic_root || is_init_active;
    let mut particle_cursor = 0usize;
    let mut det_scratch: Vec<GameV2> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut last_finalist_pair: Option<(usize, usize)> = None;
    let mut final_phase_candidates: Vec<(usize, usize)> = Vec::new();

    let mut wave_pids = [0u8; 32];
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
        let phase_sims = sims_per_phase_budget.min(rem_budget);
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
                } else if m_cur == 2 {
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
                        16.min(k_particles)
                    } else {
                        4
                    }
                } else {
                    match m_cur {
                        3 | 5 | 6 => 5,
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
            batch_hashes.clear();
            batch_obs.clear();
            batch_tok.clear();
            batch_eq.clear();
            batch_mask.clear();
            batch_priv.clear();
            batch_is_opp.clear();

            loop {
                // Stage 1: Common Random Numbers (CRN) across surviving root candidates within each wave
                // sharing persistent coherent particle worlds `0..K`, never reusing a `pid` in the same wave.
                let mut filled = 0usize;
                let mut probes = 0usize;
                let want = cur_reps.min(k_particles.saturating_sub(wave_pids_dispatched));
                while filled < want && probes < k_particles {
                    let pid = (particle_cursor % k_particles) as u8;
                    particle_cursor = particle_cursor.wrapping_add(1);
                    probes += 1;
                    let pbit = 1u64 << (pid as usize);
                    if (wave_pid_used & pbit) == 0 {
                        wave_pid_used |= pbit;
                        wave_pids[filled] = pid;
                        wave_seeds[filled] = rng.next_u32().max(1);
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
                        tasks.push((root_ei, wave_pids[r], wave_seeds[r]));
                    }
                }
                if det_scratch.len() < tasks.len() {
                    let seed_game = particles[0];
                    det_scratch.resize(tasks.len(), seed_game);
                }
                for (ti, &(_, pid, task_seed)) in tasks.iter().enumerate() {
                    let det = &mut det_scratch[ti];
                    particles[pid as usize].clone_into(det);
                    if resample_rng_per_wave {
                        let mut local_rng = MinStdRng::new(task_seed);
                        det.state.rng = RngV2::new_exact(local_rng.next_u32().max(1));
                        det.search_round_rng_salt = None;
                        if is_mulligan {
                            shuffle_own_pile(det, observer, &mut local_rng);
                        }
                    } else {
                        // Cross-round Roll RNG CRN: every root candidate in particle `pid` rolls
                        // bit-identical Round R+1 dice even if one branch consumes RNG first.
                        let particle_salt = seed.wrapping_mul(0x9E37_79B1)
                            ^ (u32::from(pid).wrapping_add(1).wrapping_mul(0x85EB_CA77));
                        det.search_round_rng_salt = Some(particle_salt.max(1));
                    }
                }

                // Stage 2: sequential tree descent with inner-wave deadline check
                to_encode.clear();
                for (ti, &(root_ei, pid, _)) in tasks.iter().enumerate() {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        stats.stop_reason = "deadline";
                        break;
                    }
                    let det = &mut det_scratch[ti];
                    let Some((leaf_node, leaf_actor, term_opt)) = tree
                        .descend_from_root_edge_inner(
                            reg,
                            det,
                            root_ei,
                            pid,
                            cfg.c_puct,
                            &mut path_scratch,
                            true,
                            resample_rng_per_wave,
                            cfg.rpo_mcts,
                            root_round,
                            cfg.mg_round_cutoff,
                            cfg.na_st_mpc_rho,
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
                        det_idx: ti,
                        leaf_actor,
                        root_ei,
                        pid,
                        path: path_scratch.clone(),
                    });
                }

                if !to_encode.is_empty() {
                    // Stage 3: encode & hash non-terminal leaves (rayon-parallel for >= 16 leaves)
                    let det_slice = &det_scratch[..tasks.len()];
                    let encode_one = |item: &ToEncode| -> EncodedLeaf {
                        let mut obs = [0.0f32; ACTOR_OBS_DIM];
                        let mut tok = [0i32; NUM_ENTITY_TOKENS];
                        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
                        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
                        let mut priv_vec = [0.0f32; PRIVILEGED_DIM];
                        let leaf_game = &det_slice[item.det_idx];
                        let bits = encode_actor_f32_mask(
                            reg, leaf_game, &mut obs, &mut tok, &mut eq, &mut mask,
                        );
                        let mut hash = hash_public_obs(&obs, &tok, &eq, bits);
                        let is_opp = use_opp_oracle && item.leaf_actor != observer;
                        if is_opp {
                            encode_critic_priv(reg, &leaf_game.state, &mut priv_vec);
                            hash = hash_mix_priv(hash, &priv_vec);
                        }
                        EncodedLeaf {
                            obs,
                            tok,
                            eq,
                            mask,
                            priv_vec,
                            is_opp,
                            bits,
                            hash,
                        }
                    };
                    let encoded: Vec<EncodedLeaf> = if to_encode.len() >= 16 {
                        to_encode.par_iter().map(encode_one).collect()
                    } else {
                        to_encode.iter().map(encode_one).collect()
                    };

                    // Stage 4: resolve cache hits immediately (reverting VL) & deduplicate misses
                    for (item, enc) in to_encode.drain(..).zip(encoded) {
                        let leaf_state = &det_slice[item.det_idx].state;
                        if let Some((cached_lp, cached_val)) = eval_cache.get(&enc.hash) {
                            stats.cache_hits = stats.cache_hits.saturating_add(1);
                            let rv = if item.leaf_actor == observer {
                                *cached_val
                            } else {
                                -*cached_val
                            } as f64;
                            if item.root_ei < n_root_edges && (item.pid as usize) < k_particles {
                                let idx = item.root_ei * k_particles + (item.pid as usize);
                                pq_sum[idx] += rv;
                                pq_sum2[idx] += rv * rv;
                                pq_cnt[idx] = pq_cnt[idx].saturating_add(1);
                            }
                            if let Some(ln) = item.leaf_node {
                                tree.expand_node(
                                    ln,
                                    item.leaf_actor,
                                    reg,
                                    leaf_state,
                                    cached_lp,
                                    enc.bits,
                                    *cached_val,
                                );
                            }
                            tree.revert_virtual_loss(&item.path);
                            tree.backup(&item.path, item.leaf_actor, *cached_val);
                            continue;
                        }
                        let batch_slot = if let Some(existing) =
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
                            batch_mask.extend_from_slice(&enc.mask);
                            if use_opp_oracle {
                                batch_priv.extend_from_slice(&enc.priv_vec);
                                batch_is_opp.push(enc.is_opp);
                            }
                            slot
                        };
                        pending.push(PendingLeaf {
                            leaf_node: item.leaf_node,
                            leaf_state: *leaf_state,
                            leaf_actor: item.leaf_actor,
                            root_ei: item.root_ei,
                            pid: item.pid,
                            path: item.path,
                            bits: enc.bits,
                            batch_slot,
                        });
                    }
                }

                // When cache hits thin a GPU wave below `target_bucket`, boundedly collect extra
                // CRN reps to pack the batch without jumping into the next bucket.
                let bsz = batch_hashes.len();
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

            if !batch_hashes.is_empty() {
                let bsz = batch_hashes.len();
                // Stage 5: align GPU batch bucketing with `SearchEvaluator::batch_bucket`.
                let padded_bsz = eval.batch_bucket(bsz);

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
                stats.gpu_evals = stats.gpu_evals.saturating_add(bsz as u32);
                stats.padded_evals = stats
                    .padded_evals
                    .saturating_add(padded_bsz.saturating_sub(bsz) as u32);
                let t_gpu0 = Instant::now();
                let (packed_vec, stride) = if use_opp_oracle {
                    (
                        eval.eval_leaves_with_oracle(
                            &batch_obs,
                            &batch_tok,
                            &batch_eq,
                            &batch_priv,
                            &batch_mask,
                            bsz,
                        ),
                        LEAVES_ORACLE_STRIDE,
                    )
                } else {
                    // Zero-covariate-shift `V_pub` evaluation!
                    (
                        eval.eval_leaves(&batch_obs, &batch_tok, &batch_eq, &batch_mask, bsz),
                        LEAVES_STRIDE,
                    )
                };
                stats.gpu_ms = stats
                    .gpu_ms
                    .saturating_add(t_gpu0.elapsed().as_millis().min(u32::MAX as u128) as u32);

                // Stage 6: cache & backpropagate only real entries `0..bsz`
                batch_vals.clear();
                for (bi, &h) in batch_hashes.iter().enumerate() {
                    let row = &packed_vec[bi * stride..(bi + 1) * stride];
                    let mut lp_arr = [0.0f32; ACTION_SPACE_SIZE];
                    lp_arr.copy_from_slice(&row[..ACTION_SPACE_SIZE]);
                    let raw_v = if use_opp_oracle && batch_is_opp[bi] {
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

                for p in &pending {
                    let row = &packed_vec[p.batch_slot * stride..(p.batch_slot + 1) * stride];
                    let lrow = &row[..ACTION_SPACE_SIZE];
                    let val = batch_vals[p.batch_slot];
                    let rv = if p.leaf_actor == observer { val } else { -val } as f64;
                    if p.root_ei < n_root_edges && (p.pid as usize) < k_particles {
                        let idx = p.root_ei * k_particles + (p.pid as usize);
                        pq_sum[idx] += rv;
                        pq_sum2[idx] += rv * rv;
                        pq_cnt[idx] = pq_cnt[idx].saturating_add(1);
                    }
                    if let Some(ln) = p.leaf_node {
                        tree.expand_node(ln, p.leaf_actor, reg, &p.leaf_state, lrow, p.bits, val);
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

            // Safe intra-phase early stopping (fixes dead post-truncate check on m_cur == 2).
            if (deadline.is_some() || cfg.adaptive_budget)
                && total_budget >= 512
                && m_cur >= 2
                && cand_done_after >= 128
                && (cand_done_after / 128) > (prev_cand_done / 128)
            {
                let mut best_a = candidates[0].0;
                let mut best_ei = candidates[0].1;
                let mut best_q = f32::NEG_INFINITY;
                let mut best_v = 0u32;
                let mut second_ei = candidates[0].1;
                let mut second_q = f32::NEG_INFINITY;
                let mut second_v = 0u32;
                for &(a, ei) in &candidates {
                    let e = &tree.edges[ei];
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
                        best_a = a;
                    } else if q > second_q {
                        second_ei = ei;
                        second_q = q;
                        second_v = e.visits;
                    }
                }
                let q_gap = best_q - second_q;
                let cur_paired_q_std = paired_crn_diff_std(
                    &pq_sum,
                    &pq_cnt,
                    k_particles,
                    n_root_edges,
                    best_ei,
                    second_ei,
                );
                if let Some(reason) = adaptive_early_stop_reason(
                    best_v,
                    second_v,
                    q_gap,
                    p_max,
                    best_a == top_prior_action,
                    cur_paired_q_std,
                    cfg.adaptive_budget,
                ) {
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
            .map(|&(a, _)| root_lp[a])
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
            let rel1 = if root_lp[a1].is_finite() && max_cand_lp.is_finite() {
                root_lp[a1] - max_cand_lp
            } else {
                -4.0
            };
            let rel2 = if root_lp[a2].is_finite() && max_cand_lp.is_finite() {
                root_lp[a2] - max_cand_lp
            } else {
                -4.0
            };
            let root_rel1 = if root_lp[a1].is_finite() && root_max_lp.is_finite() {
                root_lp[a1] - root_max_lp
            } else {
                -4.0
            };
            let root_rel2 = if root_lp[a2].is_finite() && root_max_lp.is_finite() {
                root_lp[a2] - root_max_lp
            } else {
                -4.0
            };
            let mut s1 = halving_score_with_phase_and_ood(
                rel1,
                root_rel1,
                q1,
                e1.visits,
                max_visits,
                is_stochastic_root,
                prior_floor,
                ood_threshold,
            );
            let mut s2 = halving_score_with_phase_and_ood(
                rel2,
                root_rel2,
                q2,
                e2.visits,
                max_visits,
                is_stochastic_root,
                prior_floor,
                ood_threshold,
            );
            if ei1 < def_penalized_edges.len() && def_penalized_edges[ei1] {
                s1 -= 0.18;
            }
            if ei2 < def_penalized_edges.len() && def_penalized_edges[ei2] {
                s2 -= 0.18;
            }
            s2.total_cmp(&s1).then_with(|| a1.cmp(&a2))
        });
        if candidates.len() >= 2 {
            last_finalist_pair = Some((candidates[0].1, candidates[1].1));
            if cfg.quantal_eps_pool.is_finite() && cfg.quantal_eps_pool > 0.0 {
                final_phase_candidates.clear();
                final_phase_candidates.extend_from_slice(&candidates);
            }
        }
        // Live-deadline early stopping before truncating survivors (avoids m=2 -> 1 dead code).
        if (deadline.is_some() || cfg.adaptive_budget)
            && total_budget >= 512
            && phase + 1 < num_phases
            && candidates.len() >= 2
        {
            let (a0, ei0) = candidates[0];
            let (_a1, ei1) = candidates[1];
            let e0 = &tree.edges[ei0];
            let e1 = &tree.edges[ei1];
            if e0.visits > 0 && e1.visits > 0 {
                let q0 = e0.value_sum / (e0.visits as f32);
                let q1 = e1.value_sum / (e1.visits as f32);
                let q_gap = q0 - q1;
                let cur_paired_q_std =
                    paired_crn_diff_std(&pq_sum, &pq_cnt, k_particles, n_root_edges, ei0, ei1);
                if let Some(reason) = adaptive_early_stop_reason(
                    e0.visits,
                    e1.visits,
                    q_gap,
                    p_max,
                    a0 == top_prior_action,
                    cur_paired_q_std,
                    cfg.adaptive_budget,
                ) {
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
        // best `q0 >= 0.90`). Never cut budget when losing (`root_v_pub <= -0.95`) — desperate
        // defenses need full search depth to find outs, stalls, and lethal races.
        if phase == 0
            && phase + 1 < num_phases
            && total_budget >= 32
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
            if best_q0 >= 0.90 {
                let deadband_cap = (total_budget / 4).max(sims_used).max(2);
                if deadband_cap < total_budget {
                    total_budget = deadband_cap;
                    stats.stop_reason = "deadband_trim";
                }
            }
        }
    }

    // Final selection: choose strictly from surviving `candidates` (never resurrect eliminated edges
    // on deadline-truncated runs), keeping an LCB tiebreak, low-visit / stochastic prior weight,
    // and pre-halving `root_max_lp`-anchored OOD tail penalty.
    let (action_idx, best_q) = {
        let surv_max_v = candidates
            .iter()
            .map(|&(_, ei)| tree.edges[ei].visits)
            .max()
            .unwrap_or(0);
        let surv_max_lp = candidates
            .iter()
            .map(|&(a, _)| root_lp[a])
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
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
        let mut best_finalist: Option<(usize, f32, f32)> = None;
        for (ci, &(a, ei)) in candidates.iter().enumerate() {
            let e = &tree.edges[ei];
            let q = if e.visits > 0 {
                (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0)
            } else {
                root_v_pub
            };
            let bounded_rel = if root_lp[a].is_finite() && surv_max_lp.is_finite() {
                (root_lp[a] - surv_max_lp).clamp(-4.0, 0.0)
            } else {
                -4.0
            };
            let root_rel = if root_lp[a].is_finite() && root_max_lp.is_finite() {
                root_lp[a] - root_max_lp
            } else {
                -4.0
            };
            let ood_tail = ood_tail_penalty(root_rel, is_stochastic_root, ood_threshold);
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
            let score =
                q - lcb_tiebreak + final_prior_w * bounded_rel + ood_tail + def_pen + dro_pen;
            if best_finalist.is_none_or(|(ba, _, bs)| score > bs || (score == bs && a < ba)) {
                best_finalist = Some((a, q, score));
            }
        }
        let det_choice = best_finalist
            .map(|(a, q, _)| (a, q))
            .unwrap_or((first_legal, root_v_pub));
        if cfg.quantal_eps_pool.is_finite() && cfg.quantal_eps_pool > 0.0 {
            let pool_src = if candidates.len() >= 2 {
                &candidates
            } else {
                &final_phase_candidates
            };
            let any_non_def_pen = pool_src
                .iter()
                .any(|&(_, ei)| !(ei < def_penalized_edges.len() && def_penalized_edges[ei]));
            let mut pool_entries: [(usize, f32, u32); ACTION_SPACE_SIZE] =
                [(0, 0.0, 0); ACTION_SPACE_SIZE];
            let mut n_pool_entries = 0usize;
            for &(a, ei) in pool_src {
                if any_non_def_pen && ei < def_penalized_edges.len() && def_penalized_edges[ei] {
                    continue;
                }
                let e = &tree.edges[ei];
                if e.visits > 0 && n_pool_entries < ACTION_SPACE_SIZE {
                    let q = (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0);
                    pool_entries[n_pool_entries] = (a, q, e.visits);
                    n_pool_entries += 1;
                }
            }
            select_quantal_eps_pool_action(
                &pool_entries[..n_pool_entries],
                cfg.quantal_eps_pool,
                seed,
                root_obs_hash,
            )
            .unwrap_or(det_choice)
        } else {
            det_choice
        }
    };
    let mut all_root: Vec<SearchCandidate> = Vec::with_capacity(legal_count);
    let mut ei = tree.nodes[0].first_edge;
    while ei >= 0 {
        let e = &tree.edges[ei as usize];
        let q = if e.visits > 0 {
            (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0)
        } else {
            root_v_pub
        };
        let (pv_actors, pv_actions, pv_len) = extract_pv(&tree, ei as usize);
        all_root.push(SearchCandidate {
            action_idx: e.action_idx as usize,
            visits: e.visits,
            q,
            prior: e.prior,
            pv_actors,
            pv_actions,
            pv_len,
        });
        ei = e.next_edge;
    }
    all_root.sort_by(|a, b| {
        (b.action_idx == action_idx)
            .cmp(&(a.action_idx == action_idx))
            .then_with(|| b.visits.cmp(&a.visits))
            .then_with(|| b.q.total_cmp(&a.q))
            .then_with(|| b.prior.total_cmp(&a.prior))
            .then_with(|| a.action_idx.cmp(&b.action_idx))
    });
    let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
    let top_len = all_root.len().min(MAX_REPORTED_CANDIDATES);
    top_candidates[..top_len].copy_from_slice(&all_root[..top_len]);

    // Finalize diagnostic rollups (prior rank, rel_lp, world value dispersion, opp unseen stats).
    let chosen_lp = if root_lp[action_idx].is_finite() {
        root_lp[action_idx]
    } else {
        f32::NEG_INFINITY
    };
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
        if a != action_idx && root_lp[a].is_finite() && root_lp[a] > chosen_lp {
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
                paired_crn_diff_std(&pq_sum, &pq_cnt, k_particles, n_root_edges, ei_a, ei_b)
        {
            stats.world_q_std = s;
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
        if is_stochastic_root || is_init_active || total_visits == 0 {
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
            let key = SemanticMoveKey::from_state_action(reg, &game.state, a);
            let mut completed_q = v_mix;
            let mut ei_s = tree.nodes[0].first_edge;
            while ei_s >= 0 {
                let e = &tree.edges[ei_s as usize];
                if e.key == key {
                    if e.visits > 0 {
                        let cq_raw = e.value_sum / (e.visits as f32);
                        completed_q = if cq_raw.is_finite() {
                            cq_raw.clamp(-1.0, 1.0)
                        } else {
                            v_mix
                        };
                    }
                    break;
                }
                ei_s = e.next_edge;
            }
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
mod tests {
    use std::collections::HashSet;

    use retaim_core::v2::generated::registry::REGISTRY_V2;
    use retaim_core::v2::state::GameConfigV2;

    use super::*;

    #[test]
    fn sample_belief_det_synthesizes_diverse_cards_for_live_placeholders() {
        let reg = &REGISTRY_V2;
        let fallback = reg.find_entity(332004).expect("332004 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");

        let opp = 1usize;
        game.state.players[opp].dice = DicePoolV2::EMPTY;
        game.state.players[opp].dice.add(DiceKind::OmniOrAligned, 8);
        game.state.players[opp].hands.clear();
        for i in 0..5 {
            game.state.players[opp].hands.push(CardInst {
                uid: retaim_core::v2::types::Uid(500 + i),
                def_idx: fallback,
                ..CardInst::default()
            });
        }
        game.state.players[opp].pile.clear();
        for i in 0..10 {
            game.state.players[opp].pile.push(CardInst {
                uid: retaim_core::v2::types::Uid(600 + i),
                def_idx: fallback,
                ..CardInst::default()
            });
        }

        let mut belief = [0.0f32; PRIVILEGED_DIM];
        belief[0] = 2.0;
        belief[32] = 3.0;
        let mut rng = MinStdRng::new(12345);
        let det = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);

        assert_eq!(det.state.players[opp].dice.total(), 8);
        let distinct: HashSet<DefIdx> = det.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .chain(det.state.players[opp].pile.as_slice().iter())
            .map(|c| c.def_idx)
            .collect();
        assert!(
            distinct.len() > 1,
            "expected synthesized diverse opponent cards, got only {:?}",
            distinct
        );
    }

    #[test]
    fn virtual_loss_apply_and_revert_balance_to_zero() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        let mut tree = SoTree::new(0, 4);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &game.state, &lp, 0b111, 0.0);
        let path = [(0usize, 0usize), (0usize, 1usize)];
        tree.apply_virtual_loss(&path);
        assert_eq!(tree.edges[0].in_flight, 1);
        assert_eq!(tree.edges[1].in_flight, 1);
        tree.revert_virtual_loss(&path);
        assert!(tree.edges.iter().all(|e| e.in_flight == 0));
    }

    #[test]
    fn descend_from_root_edge_guards_against_actor_mismatch() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            7,
        )
        .expect("valid test game");
        let root_actor = game.state.current_actor().unwrap_or(0);
        let root_bits = game.legal_action_bits(reg);
        let first_act = root_bits.trailing_zeros() as usize;

        let mut tree = SoTree::new(root_actor, 4);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, root_actor, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei = tree.find_root_edge(first_act).expect("root edge exists");

        // Advance one step to find the actual next actor, then poison child bucket with opposite actor.
        let mut probe = game;
        if let Some(a) = Action::from_index(first_act, probe.state.waiting.is_choose_active()) {
            probe.step_rl(reg, a);
        }
        advance_forced_1_action(reg, &mut probe);
        let expected_next_actor = probe.state.current_actor().unwrap_or(0);
        let wrong_actor = expected_next_actor ^ 1;
        let (rkey, _) = child_route_key(
            outcome_bucket_key(&probe.state),
            expected_next_actor,
            root_actor,
            SHARED_PARTICLE,
            0,
        );
        tree.nodes.push(SoNode::new_with_particle(wrong_actor, 0));
        let ci = tree.children.len() as i32;
        tree.children.push(SoChild {
            route_key: rkey,
            node_idx: 1,
            next_child: tree.edges[root_ei].first_child,
        });
        tree.edges[root_ei].first_child = ci;

        let mut path = Vec::new();
        let (expand_target, _det, leaf_actor, term) =
            tree.descend_from_root_edge(reg, game, root_ei, 1.5, &mut path);
        assert!(term.is_none());
        assert_eq!(leaf_actor, expected_next_actor);
        assert!(
            expand_target.is_none(),
            "must NOT expand or overwrite a child node owned by a different actor"
        );
        assert_eq!(tree.nodes[1].actor, wrong_actor);
    }

    #[test]
    fn sample_belief_det_reseeds_rng_and_shuffles_own_pile() {
        let reg = &REGISTRY_V2;
        let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
        let game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(98765);
        let det1 = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
        let det2 = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);

        assert_ne!(
            det1.state.rng, det2.state.rng,
            "sample_belief_determinization must reseed det.state.rng across worlds"
        );
        let orig_pile: Vec<DefIdx> = game.state.players[0]
            .pile
            .as_slice()
            .iter()
            .map(|c| c.def_idx)
            .collect();
        let det1_pile: Vec<DefIdx> = det1.state.players[0]
            .pile
            .as_slice()
            .iter()
            .map(|c| c.def_idx)
            .collect();
        assert_ne!(
            orig_pile, det1_pile,
            "sample_belief_determinization must shuffle observer's own draw pile"
        );
    }

    #[test]
    fn so_tree_dynamically_adds_newly_legal_edges_preserving_visits() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        let mut tree = SoTree::new(0, 4);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &game.state, &lp, 0b0011, 0.2);
        let e0 = tree.find_root_edge(0).expect("edge 0 exists");
        tree.edges[e0].visits = 7;
        tree.edges[e0].value_sum = 3.5;

        // Expand with newly legal action bit 2
        tree.expand_node(0, 0, reg, &game.state, &lp, 0b0111, 0.2);
        let e0_after = tree.find_root_edge(0).expect("edge 0 still exists");
        let e2 = tree.find_root_edge(2).expect("edge 2 dynamically added");
        assert_eq!(e0_after, e0);
        assert_eq!(tree.edges[e0_after].visits, 7);
        assert_eq!(tree.edges[e2].visits, 0);
        assert!(tree.has_edge_key(0, SemanticMoveKey::from_state_action(reg, &game.state, 2)));
    }

    #[test]
    fn sample_belief_det_synthesizes_eight_opp_dice_in_roll_phase() {
        let reg = &REGISTRY_V2;
        let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(54321);

        game.state.phase = PhaseKind::Roll;
        game.state.waiting = WaitingV2::RerollDice {
            who: 0,
            remaining: 1,
        };
        game.state.players[1].dice = DicePoolV2::EMPTY;
        let det_roll = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
        assert_eq!(det_roll.state.players[1].dice.total(), 8);

        // Stale leftover opponent die (1) during Roll+RerollDice must still sample 8 dice.
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::Pyro, 1);
        let det_stale = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
        assert_eq!(det_stale.state.players[1].dice.total(), 8);

        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[1].dice = DicePoolV2::EMPTY;
        let det_action = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
        assert_eq!(det_action.state.players[1].dice.total(), 0);
    }

    #[test]
    fn halving_score_does_not_veto_higher_q_under_collapsed_prior() {
        // room162 rpc 88: q=-0.527 must beat q=-0.543 even with collapsed prior rel_lp = -18.0
        let better_162 = halving_score(-18.0, -0.527, 2000, 2000);
        let worse_162 = halving_score(0.0, -0.543, 2000, 2000);
        assert!(
            better_162 > worse_162,
            "room162 rpc 88 regression: {better_162} <= {worse_162}"
        );

        // room8858 rpc 28: q=-0.563 must beat q=-0.625 even with collapsed prior rel_lp = -18.0
        let better_8858 = halving_score(-18.0, -0.563, 2000, 2000);
        let worse_8858 = halving_score(0.0, -0.625, 2000, 2000);
        assert!(
            better_8858 > worse_8858,
            "room8858 rpc 28 regression: {better_8858} <= {worse_8858}"
        );
    }

    #[test]
    fn stochastic_root_preserves_prior_floor_against_mc_noise() {
        // room4083 rpc 1: tiny-prior mulligan (rel_lp=-12.5) with +0.0008 MC noise must NOT beat top prior
        let noise_pick = halving_score_with_phase(-12.5, -12.5, 0.5495, 898, 898, true, 0.022);
        let top_prior_pick = halving_score_with_phase(0.0, 0.0, 0.5487, 898, 898, true, 0.022);
        assert!(
            top_prior_pick > noise_pick,
            "stochastic mulligan noise regression: {top_prior_pick} <= {noise_pick}"
        );

        // A genuine +0.08 Q advantage CAN still override a mildly lower prior (rel_lp=-1.5)
        let strong_alt = halving_score_with_phase(-1.5, -1.5, 0.62, 898, 898, true, 0.022);
        let weaker_top = halving_score_with_phase(0.0, 0.0, 0.54, 898, 898, true, 0.022);
        assert!(
            strong_alt > weaker_top,
            "expected genuine +0.08 Q edge to beat mildly lower prior: {strong_alt} <= {weaker_top}"
        );

        // room5242 rpc 8: extreme-OOD 6-dice DeclareEnd (rel_lp=-48.8, prior=6.26e-22) must be
        // penalized enough not to beat a reasonable alternative at Q=-0.071 with rel_lp=-18.
        let ood_end = halving_score_with_phase(-48.8, -48.8, 0.048, 3949, 3949, false, 0.0);
        let normal_alt = halving_score_with_phase(-18.0, -18.0, -0.071, 3949, 3949, false, 0.0);
        assert!(
            normal_alt > ood_end,
            "extreme OOD tail regression: normal_alt={normal_alt} <= ood_end={ood_end}"
        );

        // Even after top-prior elimination shifts surviving rel_lp to (-30.8, 0.0), anchoring
        // ood_tail to pre-halving root_max_lp (-48.8, -18.0) keeps normal_alt ahead of ood_end.
        let ood_after_elim = halving_score_with_phase(-30.8, -48.8, 0.048, 3949, 3949, false, 0.0);
        let alt_after_elim = halving_score_with_phase(0.0, -18.0, -0.071, 3949, 3949, false, 0.0);
        assert!(
            alt_after_elim > ood_after_elim,
            "OOD tail must stay anchored to pre-halving root_max_lp: {alt_after_elim} <= {ood_after_elim}"
        );
    }

    #[test]
    fn descend_lazily_appends_unseen_edges_instead_of_aborting_depth1() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            7,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);

        let root_bits = game.legal_action_bits(reg);
        let first_act = root_bits.trailing_zeros() as usize;
        let mut probe = game;
        if let Some(a) = Action::from_index(first_act, false) {
            probe.step_rl(reg, a);
        }
        advance_forced_1_action(reg, &mut probe);
        let child_actor = probe.state.current_actor().unwrap_or(0);

        let mut tree = SoTree::new(0, 8);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei = tree.find_root_edge(first_act).expect("root edge exists");

        // Pre-expand child node 1 with one tiny-prior existing edge so all other legal actions
        // are unseen and we also verify `unseen_prior` stays bounded by existing legal avg prior.
        let child_bits = probe.legal_action_bits(reg);
        let child_is_opp = child_actor != 0;
        let mut child_reps = [(SemanticMoveKey(0), 0u8); ACTION_SPACE_SIZE];
        let n_child_reps =
            build_legal_semantic_reps(reg, &probe.state, child_bits, child_is_opp, &mut child_reps);
        assert!(n_child_reps >= 2, "need at least 2 legal moves at child");
        let existing_key = child_reps[0].0;
        let existing_act = child_reps[0].1;
        let existing_ei = tree.edges.len() as i32;
        tree.edges.push(SoEdge {
            key: existing_key,
            action_idx: existing_act,
            prior: 0.002,
            prior_count: 1,
            visits: 0,
            in_flight: 0,
            avail_count: 0,
            value_sum: 0.0,
            first_child: -1,
            next_edge: -1,
        });
        let (rkey, child_pid) = child_route_key(
            outcome_bucket_key(&probe.state),
            child_actor,
            0,
            SHARED_PARTICLE,
            0,
        );
        tree.nodes.push(SoNode {
            actor: child_actor,
            particle_id: child_pid,
            expanded: true,
            in_flight_expand: false,
            eval_value: 0.0,
            first_edge: existing_ei,
            pub_infoset_hash: 0,
        });
        let ci = tree.children.len() as i32;
        tree.children.push(SoChild {
            route_key: rkey,
            node_idx: 1,
            next_child: tree.edges[root_ei].first_child,
        });
        tree.edges[root_ei].first_child = ci;

        let mut path = Vec::new();
        let (expand_target, _det, _leaf_actor, _term) =
            tree.descend_from_root_edge(reg, game, root_ei, 1.5, &mut path);
        assert!(
            tree.nodes[1].first_edge != existing_ei,
            "expected unseen legal edges to be lazily appended on child node 1"
        );
        // Post-`v5.1`: unseen opponent-node edges cap at `<= 0.04` (tuning `<= 0.005`) to prevent
        // PUCT exploration blowup while avoiding World-0 starvation; own nodes remain `<= avg (0.002)`.
        let mut cur_e = tree.nodes[1].first_edge;
        while cur_e >= 0 {
            let e = &tree.edges[cur_e as usize];
            if e.action_idx != existing_act {
                if child_actor != 0 {
                    let cap = if e.key == OPP_TUNE_COLLAPSED_KEY
                        || (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&(e.action_idx as usize))
                    {
                        0.005
                    } else {
                        0.04
                    };
                    assert!(
                        e.prior > 0.0 && e.prior <= cap + 1e-6,
                        "opp unseen prior {} outside (0, {cap}]",
                        e.prior
                    );
                } else {
                    assert!(
                        e.prior <= 0.002 + 1e-6,
                        "own unseen prior {} exceeded existing avg 0.002",
                        e.prior
                    );
                }
            }
            cur_e = e.next_edge;
        }
        assert!(
            path.len() >= 2,
            "expected descent to step through child node 1 instead of aborting at depth 1 (got path len {})",
            path.len()
        );
        assert_ne!(expand_target, Some(1));
    }

    #[test]
    fn sample_belief_det_synthesizes_unattached_placeholders_when_hand_has_attachment() {
        use retaim_core::v2::state::AttachmentInst;
        use retaim_core::v2::types::Uid;

        let reg = &REGISTRY_V2;
        let fallback = reg.find_entity(332004).expect("332004 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");

        let opp = 1usize;
        game.state.players[opp].hands.clear();
        for i in 0..5 {
            game.state.players[opp].hands.push(CardInst {
                uid: Uid(500 + i),
                def_idx: fallback,
                ..CardInst::default()
            });
        }
        game.state.players[opp].pile.clear();
        for i in 0..10 {
            game.state.players[opp].pile.push(CardInst {
                uid: Uid(600 + i),
                def_idx: fallback,
                ..CardInst::default()
            });
        }
        // Attach a status to hand card UID 500 so opp.attachments is non-empty.
        game.state.players[opp].attachments.push(AttachmentInst {
            uid: Uid(900),
            def_idx: reg.common_defs.conductive,
            host_uid: Uid(500),
            ..AttachmentInst::default()
        });

        let mut belief = [0.0f32; PRIVILEGED_DIM];
        belief[32] = 2.0;
        let mut rng = MinStdRng::new(777);
        let det = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);

        // Attached card UID 500 must stay pinned in slot 0 with attachment intact, while its
        // def_idx is synthesized across determinizations instead of frozen to `fallback` (332004).
        assert_eq!(det.state.players[opp].hands.as_slice()[0].uid, Uid(500));
        assert_eq!(det.state.players[opp].attachments.len(), 1);
        assert_eq!(
            det.state.players[opp].attachments.as_slice()[0].host_uid,
            Uid(500)
        );
        let mut slot0_defs: HashSet<DefIdx> = HashSet::new();
        for s in 1..12u32 {
            let mut r2 = MinStdRng::new(777 + s * 31);
            let d2 = sample_belief_determinization(reg, &game, 0, &belief, &mut r2);
            assert_eq!(d2.state.players[opp].hands.as_slice()[0].uid, Uid(500));
            slot0_defs.insert(d2.state.players[opp].hands.as_slice()[0].def_idx);
        }
        assert!(
            slot0_defs.len() > 1,
            "expected attached placeholder slot 0 to be synthesized (not pinned to 332004), got {:?}",
            slot0_defs
        );
        // All opponent hand+pile slots must be synthesized into diverse cards.
        let all_defs: HashSet<DefIdx> = det.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .chain(det.state.players[opp].pile.as_slice().iter())
            .map(|c| c.def_idx)
            .collect();
        assert!(
            all_defs.len() > 1,
            "expected opponent placeholders to be synthesized even when one card has attachment, got {:?}",
            all_defs
        );
    }

    #[test]
    fn reroll_dedup_collapses_equivalent_presets_and_sums_priors() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1601, 1602, 1603],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Roll;
        game.state.waiting = WaitingV2::RerollDice {
            who: 0,
            remaining: 1,
        };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::Geo, 6);
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 2);

        let mut root_lp = [-10.0f32; ACTION_SPACE_SIZE];
        root_lp[IDX_REROLL_BASE] = -1.0; // keep all
        root_lp[IDX_REROLL_BASE + 1] = -2.0; // keep active (Geo) -> identical keep pool (none rerolled)
        root_lp[IDX_REROLL_BASE + 2] = -3.0; // keep team (Geo) -> identical keep pool
        let mut bits = 0u128;
        bits |= (1u128 << IDX_REROLL_BASE)
            | (1u128 << (IDX_REROLL_BASE + 1))
            | (1u128 << (IDX_REROLL_BASE + 2));

        let mut tree = SoTree::new(0, 4);
        tree.expand_node(0, 0, reg, &game.state, &root_lp, bits, 0.0);
        let p_before: f32 = (IDX_REROLL_BASE..=IDX_REROLL_BASE + 2)
            .map(|a| tree.edges[tree.find_root_edge(a).unwrap()].prior)
            .sum();

        let mut candidates = vec![
            (
                IDX_REROLL_BASE,
                tree.find_root_edge(IDX_REROLL_BASE).unwrap(),
            ),
            (
                IDX_REROLL_BASE + 1,
                tree.find_root_edge(IDX_REROLL_BASE + 1).unwrap(),
            ),
            (
                IDX_REROLL_BASE + 2,
                tree.find_root_edge(IDX_REROLL_BASE + 2).unwrap(),
            ),
        ];
        dedup_reroll_candidates(reg, &game, 0, &mut root_lp, &mut tree, &mut candidates);
        assert_eq!(candidates.len(), 1);
        let (kept_a, kept_ei) = candidates[0];
        assert_eq!(kept_a, IDX_REROLL_BASE);
        assert!((tree.edges[kept_ei].prior - p_before).abs() < 1e-5);
        assert!(root_lp[kept_a] > -1.0);
        for dropped_a in [IDX_REROLL_BASE + 1, IDX_REROLL_BASE + 2] {
            let dropped_ei = tree.find_root_edge(dropped_a).unwrap();
            assert_eq!(tree.edges[dropped_ei].prior, 0.0);
            assert!(root_lp[dropped_a].is_infinite() && root_lp[dropped_a].is_sign_negative());
        }
    }

    #[test]
    fn semantic_move_key_invariant_to_hand_shift_and_sums_duplicate_priors() {
        use retaim_core::v2::state::AttachmentInst;

        let reg = &REGISTRY_V2;
        let strategize = reg.find_entity(332004).expect("332004 exists");
        let paimon = reg.find_entity(322001).expect("322001 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].hands.clear();
        game.state.players[0].attachments.clear();
        game.state.players[0].hands.push(CardInst {
            uid: Uid(10),
            def_idx: strategize,
            ..CardInst::default()
        });
        game.state.players[0].hands.push(CardInst {
            uid: Uid(11),
            def_idx: paimon,
            ..CardInst::default()
        });
        game.state.players[0].hands.push(CardInst {
            uid: Uid(12),
            def_idx: strategize,
            ..CardInst::default()
        });

        let k0 = SemanticMoveKey::from_state_action(reg, &game.state, IDX_PLAY_BASE);
        let k2 = SemanticMoveKey::from_state_action(
            reg,
            &game.state,
            IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD,
        );
        assert_eq!(
            k0, k2,
            "identical unattached hand cards must share SemanticMoveKey"
        );

        let mut lp = [-10.0f32; ACTION_SPACE_SIZE];
        lp[IDX_PLAY_BASE] = -1.0;
        lp[IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD] = -2.0;
        lp[IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD] = -1.0;
        let bits = (1u128 << IDX_PLAY_BASE)
            | (1u128 << (IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD))
            | (1u128 << (IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD));
        let mut tree = SoTree::new(0, 4);
        tree.expand_node(0, 0, reg, &game.state, &lp, bits, 0.0);

        let e_strat = tree
            .find_root_edge(IDX_PLAY_BASE)
            .expect("collapsed edge keeps lowest legal action_idx");
        assert!(
            tree.find_root_edge(IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD)
                .is_none(),
            "duplicate unattached copy must merge into one semantic edge"
        );
        let e_paimon = tree
            .find_root_edge(IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD)
            .expect("distinct card keeps its own edge");
        assert!(
            (tree.edges[e_strat].prior + tree.edges[e_paimon].prior - 1.0).abs() < 1e-5,
            "priors must sum to 1.0"
        );
        assert!(
            tree.edges[e_strat].prior > 0.80,
            "duplicate unattached priors must sum together, got {}",
            tree.edges[e_strat].prior
        );

        // Shifting `Strategize` to hand slot 1 yields the exact same SemanticMoveKey.
        let mut shifted = game;
        shifted.state.players[0].hands.clear();
        shifted.state.players[0].hands.push(CardInst {
            uid: Uid(11),
            def_idx: paimon,
            ..CardInst::default()
        });
        shifted.state.players[0].hands.push(CardInst {
            uid: Uid(12),
            def_idx: strategize,
            ..CardInst::default()
        });
        let k_shifted = SemanticMoveKey::from_state_action(
            reg,
            &shifted.state,
            IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD,
        );
        assert_eq!(k_shifted, k0);

        // Attaching CostReduction to slot 0 copy separates its SemanticMoveKey from unattached slot 2.
        game.state.players[0].attachments.push(AttachmentInst {
            uid: Uid(99),
            host_uid: Uid(10),
            def_idx: reg.common_defs.cost_reduction,
            layer: 1,
            ..AttachmentInst::default()
        });
        let k0_att = SemanticMoveKey::from_state_action(reg, &game.state, IDX_PLAY_BASE);
        assert_ne!(k0_att, k2);
    }

    #[test]
    fn blind_det_zero_leak_legend_cap_and_deck_legality() {
        let reg = &REGISTRY_V2;
        let liben = reg.find_entity(322008).expect("322008 exists");
        let secret_cards = [322008u32; 30];
        let own_cards = [332004u32; 30];
        // Opponent: Ganyu (Cryo Bow), Kaeya (Cryo Sword), Sucrose (Anemo Catalyst)
        let mut game = GameV2::new_game(
            reg,
            [1301, 1202, 1303],
            &own_cards,
            [1101, 1103, 1501],
            &secret_cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        let opp = 1usize;
        game.state.players[opp].hands.clear();
        for i in 0..5 {
            game.state.players[opp].hands.push(CardInst {
                uid: Uid(500 + i),
                def_idx: liben,
                ..CardInst::default()
            });
        }
        game.state.players[opp].pile.clear();
        for i in 0..10 {
            game.state.players[opp].pile.push(CardInst {
                uid: Uid(600 + i),
                def_idx: liben,
                ..CardInst::default()
            });
        }

        // Case 1: no Legend seen -> <= 1 Legend total, strict Resonance/Weapon/Talent legality, zero leak.
        let pool_open = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(2026);
        let mut saw_non_liben = false;
        for _ in 0..16 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_open),
                true,
                &mut rng,
            );
            let mut counts: HashMap<DefIdx, u8> = HashMap::new();
            let mut legend_cnt = 0usize;
            for c in det.state.players[opp]
                .hands
                .as_slice()
                .iter()
                .chain(det.state.players[opp].pile.as_slice())
            {
                if c.def_idx != liben {
                    saw_non_liben = true;
                }
                let ed = &reg.entities[usize::from(c.def_idx)];
                assert!(is_obtainable_action_card(ed));
                if let Some(req_char) = talent_required_char_id(ed) {
                    assert!(
                        [1101, 1103, 1501].contains(&req_char),
                        "illegal talent {} leaked",
                        ed.official_id
                    );
                }
                if let Some(re) = card_required_element(ed.official_id) {
                    assert_eq!(
                        re,
                        retaim_core::types::DiceType::Cryo,
                        "illegal elemental resonance {} leaked",
                        ed.official_id
                    );
                }
                if let Some((rt, _)) = card_required_char_tag(ed.official_id) {
                    assert_eq!(
                        rt,
                        tag_bit::MONDSTADT,
                        "illegal faction resonance {}",
                        ed.official_id
                    );
                }
                if (ed.tags & tag_bit::WEAPON) != 0 {
                    assert_eq!(
                        ed.tags & (tag_bit::CLAYMORE | tag_bit::POLE),
                        0,
                        "unusable weapon {} sampled",
                        ed.official_id
                    );
                }
                if (ed.tags & tag_bit::LEGEND) != 0 {
                    legend_cnt += 1;
                }
                let cnt = counts.entry(c.def_idx).or_insert(0);
                *cnt += 1;
                assert!(
                    usize::from(*cnt) <= card_max_copies(ed),
                    "card {} exceeded copy limit",
                    ed.official_id
                );
            }
            assert!(
                legend_cnt <= 1,
                "expected <= 1 Arcane Legend, got {legend_cnt}"
            );
            assert!(
                !det.state.players[opp]
                    .initial_pile_defs
                    .as_slice()
                    .iter()
                    .all(|&d| d == liben),
                "opponent secret initial_pile_defs must be overwritten under blind_opp_deck"
            );
        }
        assert!(
            saw_non_liben,
            "blind determinization must NOT peek at secret all-Liben hand/pile"
        );

        // Case 2: Arcane Legend already seen in evidence + budget cap -> 0 Legends sampled, extra slots flagged not_initial.
        let ev = OppDeckEvidence {
            seen_initial_counts: vec![(330001, 1), (332004, 2)],
            hidden_initial_removed: 25, // unseen_budget = 30 - 28 = 2
            known_hand_slots: Vec::new(),
            ..OppDeckEvidence::default()
        };
        let pool_ev = OppLegalCardPool::build(reg, &game, 0, Some(&ev), 0.0);
        assert_eq!(pool_ev.unseen_budget, 2);
        assert!(pool_ev.legend_already_seen);
        let det_ev = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_ev),
            true,
            &mut rng,
        );
        let mut initial_slots = 0usize;
        let mut legend_cnt = 0usize;
        for c in det_ev.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .chain(det_ev.state.players[opp].pile.as_slice())
        {
            if !c.not_initial {
                initial_slots += 1;
            }
            let ed = &reg.entities[usize::from(c.def_idx)];
            if (ed.tags & tag_bit::LEGEND) != 0 {
                legend_cnt += 1;
            }
        }
        assert_eq!(legend_cnt, 0, "0 Legends may be sampled once one is seen");
        assert_eq!(
            initial_slots, 2,
            "unseen_budget must cap initial slots to 2"
        );
    }

    #[test]
    fn lethal_dfs_handles_switch_skill_declare_end_and_choose_active_forall() {
        use retaim_core::v2::state::SummonInst;
        use retaim_core::v2::types::EntryStatusKind;

        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];

        // A. Switch -> Skill lethal (active char Ganyu has 0 Pyro/Cryo? Give Ganyu dead? No:
        //    put Barbara (1201, 1 dmg normal) active with 0 Energy, Diluc (1301, 3 Pyro dmg skill)
        //    standby, 4 Pyro dice, opp 1 alive char at 3 HP -> Switch to Diluc -> Elemental Skill!)
        let mut g_switch = GameV2::new_game(
            reg,
            [1201, 1301, 1101],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        g_switch.state.phase = PhaseKind::Action;
        g_switch.state.waiting = WaitingV2::Action { who: 0 };
        g_switch.state.players[0].active_char_uid = g_switch.state.players[0].characters[0].uid;
        g_switch.state.players[0].hands.clear();
        g_switch.state.players[0].dice = DicePoolV2::EMPTY;
        g_switch.state.players[0].dice.add(DiceKind::Pyro, 4);
        g_switch.state.players[1].declared_end = true;
        g_switch.state.players[1].active_char_uid = g_switch.state.players[1].characters[0].uid;
        g_switch.state.players[1].characters[0].hp = 3;
        g_switch.state.players[1].characters[1].hp = 0;
        g_switch.state.players[1].characters[1].alive = false;
        g_switch.state.players[1].characters[2].hp = 0;
        g_switch.state.players[1].characters[2].alive = false;
        let bits_sw = g_switch.legal_action_bits(reg);
        let sw_kill = iterative_deepening_lethal_dfs(reg, &g_switch, 0, bits_sw, None);
        assert_eq!(
            sw_kill,
            Some(IDX_SWITCH_BASE + 1),
            "expected DFS to find Switch to Diluc (slot 1) -> Elemental Skill lethal"
        );

        // B. DeclareEnd end-phase summon kill when opp.declared_end == true (Oz 114011 deals 1 Electro dmg).
        let oz_def = reg.find_entity(114011).expect("Oz 114011 exists");
        let mut g_end = GameV2::new_game(
            reg,
            [1401, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        g_end.state.phase = PhaseKind::Action;
        g_end.state.waiting = WaitingV2::Action { who: 0 };
        g_end.state.players[0].active_char_uid = g_end.state.players[0].characters[0].uid;
        g_end.state.players[0].hands.clear();
        g_end.state.players[0].dice = DicePoolV2::EMPTY;
        g_end.state.players[0].summons.push(SummonInst {
            uid: Uid(800),
            def_idx: oz_def,
            entry_status: EntryStatusKind::Settled,
            // var_configs for Oz (114011): vars[0] = element (4 = Electro), vars[1] = usage (1)
            vars: [4, 1, 0, 0],
        });
        g_end.state.players[1].active_char_uid = g_end.state.players[1].characters[0].uid;
        g_end.state.players[1].characters[0].hp = 1;
        g_end.state.players[1].characters[1].hp = 0;
        g_end.state.players[1].characters[1].alive = false;
        g_end.state.players[1].characters[2].hp = 0;
        g_end.state.players[1].characters[2].alive = false;
        g_end.state.players[1].declared_end = false;
        g_end.state.players[0].listen_dirty = true;
        retaim_core::v2::primitives::ensure_listen_masks(reg, &mut g_end.state);
        assert_eq!(
            iterative_deepening_lethal_dfs(reg, &g_end, 0, g_end.legal_action_bits(reg), None),
            None,
            "must NOT return DeclareEnd lethal while opp.declared_end == false"
        );
        g_end.state.players[1].declared_end = true;
        g_end.state.first_end_player = 1;
        assert_eq!(
            iterative_deepening_lethal_dfs(reg, &g_end, 0, g_end.legal_action_bits(reg), None),
            Some(IDX_DECLARE_END),
            "expected DFS to find DeclareEnd end-phase Oz summon kill when opp.declared_end == true"
        );

        // C. 2-char & 3-char ChooseActive universal quantification (∀):
        //    Diluc (1301, strictly single-target with 0 energy) active; opp declared_end = true.
        let mut g_forall = GameV2::new_game(
            reg,
            [1301, 1201, 1101],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        g_forall.state.phase = PhaseKind::Action;
        g_forall.state.waiting = WaitingV2::Action { who: 0 };
        g_forall.state.players[0].active_char_uid = g_forall.state.players[0].characters[0].uid;
        g_forall.state.players[0].characters[0].energy = 0;
        g_forall.state.players[0].hands.clear();
        g_forall.state.players[0].dice = DicePoolV2::EMPTY;
        g_forall.state.players[0].dice.add(DiceKind::Pyro, 6);
        g_forall.state.players[1].declared_end = true;
        g_forall.state.players[1].active_char_uid = g_forall.state.players[1].characters[0].uid;
        g_forall.state.players[1].characters[0].hp = 1;
        g_forall.state.players[1].characters[1].hp = 1;
        g_forall.state.players[1].characters[2].hp = 1;
        // With 3 alive single-target 1-HP chars and only 6 Pyro dice (2 actions), NOT forced lethal:
        assert_eq!(
            iterative_deepening_lethal_dfs(
                reg,
                &g_forall,
                0,
                g_forall.legal_action_bits(reg),
                None
            ),
            None,
            "3 alive 1-HP chars with only 2 single-target actions must NOT prove forced lethal"
        );
        // With 2 alive chars (active 1 HP, standby 10 HP), NOT forced lethal:
        g_forall.state.players[1].characters[2].hp = 0;
        g_forall.state.players[1].characters[2].alive = false;
        g_forall.state.players[1].characters[1].hp = 10;
        assert_eq!(
            iterative_deepening_lethal_dfs(
                reg,
                &g_forall,
                0,
                g_forall.legal_action_bits(reg),
                None
            ),
            None,
            "surviving 10-HP standby must defeat ∀ ChooseActive lethal proof"
        );
        // With 9 Pyro dice and 3 alive 1-HP chars: ∀ opponent standby choices, Diluc wipes all 3!
        g_forall.state.players[0].dice = DicePoolV2::EMPTY;
        g_forall.state.players[0].dice.add(DiceKind::Pyro, 9);
        g_forall.state.players[1].characters[1].hp = 1;
        g_forall.state.players[1].characters[2].hp = 1;
        g_forall.state.players[1].characters[2].alive = true;
        let forall_kill = iterative_deepening_lethal_dfs(
            reg,
            &g_forall,
            0,
            g_forall.legal_action_bits(reg),
            None,
        );
        assert!(
            forall_kill.is_some_and(|a| (IDX_SKILL_BASE..IDX_PLAY_BASE).contains(&a)),
            "expected ∀ ChooseActive forced lethal skill across 3 1-HP chars, got {forall_kill:?}"
        );
    }

    #[test]
    fn init_active_prior_floor_blocks_r0_noise_but_allows_real_counter_start() {
        // `p = 2e-6` vs top-prior `p ≈ 1.0` -> `rel_lp ≈ -13.1`, clamped to `-4.0`.
        // With `prior_floor = 0.010` (InitActives), penalty is `-0.040 Q`:
        // - Blocks R0 dice-noise blunder (`+0.030 Q`).
        let top_init = halving_score_with_phase(0.0, 0.0, 0.100, 128, 128, false, 0.010);
        let noise_init = halving_score_with_phase(-13.1, -13.1, 0.130, 128, 128, false, 0.010);
        assert!(
            top_init > noise_init,
            "InitActives prior_floor=0.010 must block +0.030 Q noise override ({top_init} vs {noise_init})"
        );

        // - Still allows a genuine matchup counter-start (`+0.055 Q`).
        let counter_init = halving_score_with_phase(-13.1, -13.1, 0.155, 128, 128, false, 0.010);
        assert!(
            counter_init > top_init,
            "InitActives prior_floor=0.010 must still allow +0.055 Q counter-start ({counter_init} vs {top_init})"
        );

        // With `prior_floor = 0.0` (mid-combat `ChooseActive { is_init: false }`), `+0.030 Q` wins.
        let top_mid = halving_score_with_phase(0.0, 0.0, 0.100, 128, 128, false, 0.0);
        let mid_override = halving_score_with_phase(-13.1, -13.1, 0.130, 128, 128, false, 0.0);
        assert!(
            mid_override > top_mid,
            "mid-combat ChooseActive (prior_floor=0.0) must keep allowing +0.030 Q ({mid_override} vs {top_mid})"
        );
    }

    #[test]
    fn blind_det_pins_public_and_generated_opp_hand_slots() {
        let reg = &REGISTRY_V2;
        let lumi = reg.find_entity(116143).expect("Lumi token card 116143");
        let friendly = reg.find_entity(116146).expect("FriendlyCompanion 116146");
        let fierce = reg.find_entity(116147).expect("FierceCompanion 116147");
        let silver = reg.find_entity(116149).expect("SilverCapybara 116149");

        // Verify AOT-compiled registry tables directly (zero hardcoded card IDs in runtime!).
        assert_eq!(reg.generated_hand_cards_for(16142, 0), &[lumi]);
        assert_eq!(reg.generated_hand_cards_for(16143, 0), &[lumi]);
        assert_eq!(
            reg.generated_hand_cards_for(0, 216141),
            &[friendly, fierce, silver]
        );
        let aedon = reg.find_entity(116121).expect("Aedon token card 116121");
        assert_eq!(reg.generated_hand_cards_for(16122, 0), &[aedon]);
        assert_eq!(reg.generated_hand_cards_for(0, 216121), &[aedon]);

        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1102, 1202, 1302],
            &cards,
            GameConfigV2::default(),
            2026,
        )
        .expect("new_game");
        let opp = 1usize;
        let fallback = reg.find_entity(332004).unwrap();
        while game.state.players[opp].hands.len() < 4 {
            let uid = game.state.alloc_uid();
            game.state.players[opp].hands.push(CardInst {
                uid,
                def_idx: fallback,
                ..CardInst::default()
            });
        }
        let orig_uid0 = game.state.players[opp].hands.as_slice()[0].uid;
        let orig_uid1 = game.state.players[opp].hands.as_slice()[1].uid;

        let ev = OppDeckEvidence {
            seen_initial_counts: Vec::new(),
            hidden_initial_removed: 0,
            known_hand_slots: vec![
                (0, vec![116143], true),
                (1, vec![116146, 116147, 116149], true),
            ],
            ..OppDeckEvidence::default()
        };
        let pool = OppLegalCardPool::build(reg, &game, 0, Some(&ev), 0.0);
        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(987654);
        let mut seen_slot1 = [false; 3];
        for _ in 0..48 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool),
                true,
                &mut rng,
            );
            let h = det.state.players[opp].hands.as_slice();
            assert_eq!(h[0].uid, orig_uid0);
            assert_eq!(h[1].uid, orig_uid1);
            assert_eq!(h[0].def_idx, lumi);
            assert!(h[0].not_initial);
            assert!(h[1].not_initial);
            if h[1].def_idx == friendly {
                seen_slot1[0] = true;
            } else if h[1].def_idx == fierce {
                seen_slot1[1] = true;
            } else if h[1].def_idx == silver {
                seen_slot1[2] = true;
            } else {
                panic!("slot 1 sampled unexpected def_idx {}", h[1].def_idx);
            }
            let init_defs = det.state.players[opp].initial_pile_defs.as_slice();
            assert!(!init_defs.contains(&lumi));
            assert!(!init_defs.contains(&friendly));
            assert!(!init_defs.contains(&fierce));
            assert!(!init_defs.contains(&silver));
            // Unpinned slot 2 must remain a legal obtainable initial-deck card.
            assert!(is_obtainable_action_card(
                &reg.entities[usize::from(h[2].def_idx)]
            ));
        }
        assert_eq!(
            seen_slot1,
            [true, true, true],
            "expected slot 1 to sample all 3 AOT-compiled Linnea talent tokens"
        );
    }

    #[test]
    fn wave_in_flight_expand_skips_duplicate_observer_node_and_clears_on_expand() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::Pyro, 4);

        let root_bits = game.legal_action_bits(reg);
        // ElementalTuning keeps the turn on observer (actor 0) deterministically.
        let tune_act = (IDX_TUNE_BASE..IDX_DECLARE_END)
            .find(|&a| (root_bits >> a) & 1 != 0)
            .expect("tuning action must be legal");

        let mut tree = SoTree::new(0, 8);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei = tree.find_root_edge(tune_act).expect("tune edge exists");

        let mut path = Vec::new();
        let mut stats = SearchStats::default();
        let first = tree
            .descend_from_root_edge_inner(
                reg, &mut game, root_ei, 0, 1.5, &mut path, true, false, false, 0, false, 0.0,
                &mut stats,
            )
            .expect("first descent creates child and succeeds");
        let child_idx = first.0.expect("must return unexpanded child node");
        assert_eq!(first.1, 0, "tuning keeps turn on observer 0");
        assert!(tree.nodes[child_idx].in_flight_expand);
        assert_eq!(tree.edges[root_ei].avail_count, 1);

        // Second descent in the same wave hits the in-flight observer child and is skipped
        // without bumping `avail_count`.
        let mut game_dup = game;
        let second = tree.descend_from_root_edge_inner(
            reg,
            &mut game_dup,
            root_ei,
            0,
            1.5,
            &mut path,
            true,
            false,
            false,
            0,
            false,
            0.0,
            &mut stats,
        );
        assert!(
            second.is_none(),
            "duplicate in-flight observer node must be skipped"
        );
        assert_eq!(tree.edges[root_ei].avail_count, 1);

        // Expanding clears `in_flight_expand` so subsequent waves descend through it.
        let child_bits = game.legal_action_bits(reg);
        tree.expand_node(child_idx, 0, reg, &game.state, &lp, child_bits, 0.0);
        assert!(!tree.nodes[child_idx].in_flight_expand);
        assert!(tree.nodes[child_idx].expanded);
        let third = tree
            .descend_from_root_edge_inner(
                reg,
                &mut game_dup,
                root_ei,
                0,
                1.5,
                &mut path,
                true,
                false,
                false,
                0,
                false,
                0.0,
                &mut stats,
            )
            .expect("descent after expand must succeed");
        assert!(
            path.len() >= 2,
            "must descend past newly expanded observer child"
        );
        assert_ne!(third.0, Some(child_idx));
    }

    #[test]
    fn opp_node_unseen_prior_clamps_to_band_and_prevents_world1_suppression() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            7,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

        let root_bits = game.legal_action_bits(reg);
        let first_act = IDX_DECLARE_END;
        let mut probe = game;
        probe.step_rl(reg, Action::DeclareEnd);
        advance_forced_1_action(reg, &mut probe);
        let child_actor = probe.state.current_actor().unwrap_or(1);
        assert_eq!(child_actor, 1, "DeclareEnd hands turn to opponent 1");

        let child_bits = probe.legal_action_bits(reg);
        let mut child_reps = [(SemanticMoveKey(0), 0u8); ACTION_SPACE_SIZE];
        let n_reps =
            build_legal_semantic_reps(reg, &probe.state, child_bits, true, &mut child_reps);
        assert!(n_reps >= 2);

        // Test high existing avg (0.5) clamps down under the rare lazy-append fallback, and a
        // heavily visited existing edge is not suppressed by a 1-world unseen edge under avail_scale.
        let mut tree = SoTree::new(0, 8);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei = tree
            .find_root_edge(first_act)
            .expect("DeclareEnd edge exists");
        let existing_ei = tree.edges.len() as i32;
        tree.edges.push(SoEdge {
            key: child_reps[0].0,
            action_idx: child_reps[0].1,
            prior: 0.5,
            prior_count: 1,
            visits: 16,
            in_flight: 0,
            avail_count: 16,
            value_sum: 0.0,
            first_child: -1,
            next_edge: -1,
        });
        let (rkey, child_pid) = child_route_key(
            outcome_bucket_key(&probe.state),
            child_actor,
            0,
            SHARED_PARTICLE,
            0,
        );
        tree.nodes.push(SoNode {
            actor: child_actor,
            particle_id: child_pid,
            expanded: true,
            in_flight_expand: false,
            eval_value: 0.0,
            first_edge: existing_ei,
            pub_infoset_hash: 0,
        });
        let ci = tree.children.len() as i32;
        tree.children.push(SoChild {
            route_key: rkey,
            node_idx: 1,
            next_child: tree.edges[root_ei].first_child,
        });
        tree.edges[root_ei].first_child = ci;

        let mut path = Vec::new();
        let _ = tree.descend_from_root_edge_with_particle(reg, game, root_ei, 0, 1.5, &mut path);
        let mut total_unseen_prior = 0.0f32;
        let mut n_unseen_edges = 0usize;
        let mut cur_e = tree.nodes[1].first_edge;
        while cur_e >= 0 {
            let e = &tree.edges[cur_e as usize];
            if e.action_idx != child_reps[0].1 {
                n_unseen_edges += 1;
                total_unseen_prior += e.prior;
                let max_cap = if e.key == OPP_TUNE_COLLAPSED_KEY
                    || (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&(e.action_idx as usize))
                {
                    0.005 + 1e-6
                } else {
                    0.04 + 1e-6
                };
                assert!(
                    e.prior <= max_cap,
                    "unseen opp edge prior {} exceeded cap {max_cap} (action={})",
                    e.prior,
                    e.action_idx
                );
            }
            cur_e = e.next_edge;
        }
        assert!(n_unseen_edges > 0);
        assert!(
            total_unseen_prior <= 0.08 + 1e-5,
            "total unseen opp prior budget {total_unseen_prior} exceeded 0.08"
        );
        assert!(path.len() >= 2);
        assert_eq!(
            path[1].1, existing_ei as usize,
            "16-visit existing opp edge must not be hijacked by 1-world unseen edge under true avail_scale"
        );
    }

    #[test]
    fn action_root_prior_floor_filters_noise_but_allows_tactical_rescue() {
        // At v=2048, prior_floor=0.006 with bounded_lp clamped to [-4, 0] -> max prior margin = 0.024 Q.
        let top_prior = halving_score_with_phase(0.0, 0.0, 0.40, 2048, 2048, false, 0.006);
        let noise_override = halving_score_with_phase(-6.0, -6.0, 0.415, 2048, 2048, false, 0.006);
        assert!(
            top_prior > noise_override,
            "expected prior_floor=0.006 to block +0.015 noise override from p~0.002"
        );
        let tactical_rescue = halving_score_with_phase(-6.0, -6.0, 0.48, 2048, 2048, false, 0.006);
        assert!(
            tactical_rescue > top_prior,
            "expected prior_floor=0.006 to still permit genuine +0.08 tactical rescue"
        );
    }

    #[test]
    fn mulligan_dedup_collapses_duplicate_kept_multisets_and_sums_priors() {
        let reg = &REGISTRY_V2;
        let strat = reg.find_entity(332004).expect("332004 exists");
        let liben = reg.find_entity(322008).expect("322008 exists");
        let paimon = reg.find_entity(322001).expect("322001 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.waiting = WaitingV2::SwitchHands { who: 0 };
        game.state.players[0].hands.clear();
        for (i, d) in [strat, strat, liben, paimon, liben].into_iter().enumerate() {
            game.state.players[0].hands.push(CardInst {
                uid: Uid(100 + i as u16),
                def_idx: d,
                ..CardInst::default()
            });
        }

        // Mask 0b00001 replaces slot 0 (keeps {strat, liben, paimon, liben})
        // Mask 0b00010 replaces slot 1 (keeps {strat, liben, paimon, liben}) -> equivalent!
        // Mask 0b00100 replaces slot 2 (keeps {strat, strat, paimon, liben}) -> distinct!
        let m1 = IDX_MULLIGAN_BASE + 0b00001;
        let m2 = IDX_MULLIGAN_BASE + 0b00010;
        let m3 = IDX_MULLIGAN_BASE + 0b00100;
        let mut root_lp = [-10.0f32; ACTION_SPACE_SIZE];
        root_lp[m1] = -1.0;
        root_lp[m2] = -2.0;
        root_lp[m3] = -3.0;
        let bits = (1u128 << m1) | (1u128 << m2) | (1u128 << m3);

        let mut tree = SoTree::new(0, 4);
        tree.expand_node(0, 0, reg, &game.state, &root_lp, bits, 0.0);
        let p_dup_before = tree.edges[tree.find_root_edge(m1).unwrap()].prior
            + tree.edges[tree.find_root_edge(m2).unwrap()].prior;

        let mut candidates = vec![
            (m1, tree.find_root_edge(m1).unwrap()),
            (m2, tree.find_root_edge(m2).unwrap()),
            (m3, tree.find_root_edge(m3).unwrap()),
        ];
        dedup_mulligan_candidates(&game, 0, &mut root_lp, &mut tree, &mut candidates);
        assert_eq!(
            candidates.len(),
            2,
            "equivalent mulligan masks must collapse to 2"
        );
        let e1 = tree.find_root_edge(m1).unwrap();
        let e2 = tree.find_root_edge(m2).unwrap();
        assert!((tree.edges[e1].prior - p_dup_before).abs() < 1e-5);
        assert_eq!(tree.edges[e2].prior, 0.0);
        assert!(root_lp[m1] > -1.0);
        assert!(root_lp[m2].is_infinite() && root_lp[m2].is_sign_negative());
    }

    #[test]
    fn defensive_opp_lethal_guard_catches_summon_kill_and_ignores_hidden_hand() {
        use retaim_core::v2::state::SummonInst;
        use retaim_core::v2::types::EntryStatusKind;

        let reg = &REGISTRY_V2;
        let oz_def = reg.find_entity(114011).expect("Oz 114011 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1401, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[0].characters[0].hp = 1;
        game.state.players[0].characters[1].hp = 0;
        game.state.players[0].characters[1].alive = false;
        game.state.players[0].characters[2].hp = 0;
        game.state.players[0].characters[2].alive = false;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].declared_end = true;
        game.state.first_end_player = 1;
        game.state.players[1].summons.push(SummonInst {
            uid: Uid(850),
            def_idx: oz_def,
            entry_status: EntryStatusKind::Settled,
            vars: [4, 1, 0, 0],
        });
        game.state.players[1].listen_dirty = true;
        retaim_core::v2::primitives::ensure_listen_masks(reg, &mut game.state);

        // Zero belief & empty opp dice: DeclareEnd resolves End Phase and Oz kills player 0.
        let belief = [0.0f32; PRIVILEGED_DIM];
        let cands = vec![(IDX_DECLARE_END, 0usize)];
        let flags = find_defensive_opp_lethal_candidates(reg, &game, 0, &belief, &cands, None);
        assert_eq!(
            flags,
            vec![true],
            "DeclareEnd into Oz summon kill must be flagged lethal"
        );

        // Danger gate inactive when healthy (> 1 alive and total HP > 12).
        game.state.players[0].characters[1].hp = 10;
        game.state.players[0].characters[1].alive = true;
        game.state.players[0].characters[2].hp = 10;
        game.state.players[0].characters[2].alive = true;
        let healthy_flags =
            find_defensive_opp_lethal_candidates(reg, &game, 0, &belief, &cands, None);
        assert_eq!(healthy_flags, vec![false]);

        // Zero-leak check: when opponent has hidden dice faces (0 belief) and player 0 has
        // 1 alive char at 3 HP (survives 0-dice turn), guard must NOT peek at opponent's raw Pyro dice.
        let mut g_leak = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1301, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        g_leak.state.phase = PhaseKind::Action;
        g_leak.state.waiting = WaitingV2::Action { who: 0 };
        g_leak.state.players[0].active_char_uid = g_leak.state.players[0].characters[0].uid;
        g_leak.state.players[0].characters[0].hp = 3;
        g_leak.state.players[0].characters[1].hp = 0;
        g_leak.state.players[0].characters[1].alive = false;
        g_leak.state.players[0].characters[2].hp = 0;
        g_leak.state.players[0].characters[2].alive = false;
        g_leak.state.players[1].active_char_uid = g_leak.state.players[1].characters[0].uid;
        g_leak.state.players[1].dice = DicePoolV2::EMPTY;
        g_leak.state.players[1].dice.add(DiceKind::Pyro, 3);
        let no_leak_flags =
            find_defensive_opp_lethal_candidates(reg, &g_leak, 0, &belief, &cands, None);
        assert_eq!(
            no_leak_flags,
            vec![false],
            "guard must not peek at raw hidden opponent dice lanes when belief is zero"
        );
    }

    #[test]
    fn gpu_batch_bucket_selector_uses_finer_buckets() {
        let cases = [
            (0, 1),
            (1, 1),
            (8, 8),
            (9, 16),
            (16, 16),
            (17, 24),
            (24, 24),
            (25, 32),
            (32, 32),
            (33, 48),
            (48, 48),
            (49, 64),
            (64, 64),
            (65, 65),
        ];
        for (input, expected) in cases {
            assert_eq!(
                crate::evaluator::eval_batch_bucket_gpu(input),
                expected,
                "eval_batch_bucket_gpu({input}) expected {expected}"
            );
        }
    }

    #[test]
    fn flat_child_arena_handles_all_16_particles_without_collision() {
        let mut tree = SoTree::new(0, 8);
        tree.edges.push(SoEdge {
            key: SemanticMoveKey::pack(5, 0, 0, 0),
            action_idx: IDX_DECLARE_END as u8,
            prior: 1.0,
            prior_count: 1,
            visits: 0,
            in_flight: 0,
            avail_count: 0,
            value_sum: 0.0,
            first_child: -1,
            next_edge: -1,
        });
        tree.nodes[0].first_edge = 0;

        let mut node_ids = HashSet::new();
        for p in 0..MAX_PARTICLES as u8 {
            let (rkey, child_pid) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, p);
            let (nid, created) = tree.get_or_insert_child(0, rkey, 1, child_pid);
            assert!(created, "particle {p} must allocate its own child node");
            assert_eq!(tree.nodes[nid].particle_id, p);
            assert!(node_ids.insert(nid));
        }
        assert_eq!(tree.children.len(), MAX_PARTICLES);
        assert_eq!(node_ids.len(), MAX_PARTICLES);

        // Re-querying returns the exact same node indices without allocating extra children.
        for p in 0..MAX_PARTICLES as u8 {
            let (rkey, child_pid) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, p);
            let (nid, created) = tree.get_or_insert_child(0, rkey, 1, child_pid);
            assert!(!created);
            assert_eq!(tree.nodes[nid].particle_id, p);
        }
        assert_eq!(tree.children.len(), MAX_PARTICLES);
    }

    #[test]
    fn particle_partitioned_opp_nodes_have_zero_unseen_and_isolated_priors() {
        let reg = &REGISTRY_V2;
        let strat = reg.find_entity(332004).expect("332004 exists");
        let paimon = reg.find_entity(322001).expect("322001 exists");
        let cards = [332004u32; 30];
        let mut base = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            7,
        )
        .expect("valid test game");
        base.state.phase = PhaseKind::Action;
        base.state.waiting = WaitingV2::Action { who: 0 };
        base.state.players[0].active_char_uid = base.state.players[0].characters[0].uid;
        base.state.players[1].active_char_uid = base.state.players[1].characters[0].uid;
        base.state.players[0].dice = DicePoolV2::EMPTY;
        base.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        base.state.players[1].dice = DicePoolV2::EMPTY;
        base.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

        let mut g_p0 = base;
        g_p0.state.players[1].hands.clear();
        g_p0.state.players[1].hands.push(CardInst {
            uid: Uid(901),
            def_idx: strat,
            ..CardInst::default()
        });
        let mut g_p1 = base;
        g_p1.state.players[1].hands.clear();
        g_p1.state.players[1].hands.push(CardInst {
            uid: Uid(902),
            def_idx: paimon,
            ..CardInst::default()
        });

        let root_bits = base.legal_action_bits(reg);
        let mut tree = SoTree::new(0, 16);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &base.state, &lp, root_bits, 0.0);
        let root_ei = tree
            .find_root_edge(IDX_DECLARE_END)
            .expect("DeclareEnd edge exists");

        let mut path = Vec::new();
        let mut stats = SearchStats::default();

        // Particle 0 creates & expands opponent node O_0 with exact full priors.
        let mut g_p0_work = g_p0;
        let r0 = tree
            .descend_from_root_edge_inner(
                reg,
                &mut g_p0_work,
                root_ei,
                0,
                1.5,
                &mut path,
                true,
                false,
                false,
                0,
                false,
                0.0,
                &mut stats,
            )
            .expect("p0 first descend");
        let o0 = r0.0.expect("creates O_0");
        assert_eq!(r0.1, 1);
        assert_eq!(tree.nodes[o0].particle_id, 0);
        tree.expand_node(
            o0,
            1,
            reg,
            &g_p0_work.state,
            &lp,
            g_p0_work.legal_action_bits(reg),
            0.0,
        );

        // Particle 1 creates & expands a DISTINCT opponent node O_1 with exact full priors.
        let mut g_p1_work = g_p1;
        let r1 = tree
            .descend_from_root_edge_inner(
                reg,
                &mut g_p1_work,
                root_ei,
                1,
                1.5,
                &mut path,
                true,
                false,
                false,
                0,
                false,
                0.0,
                &mut stats,
            )
            .expect("p1 first descend");
        let o1 = r1.0.expect("creates O_1");
        assert_eq!(r1.1, 1);
        assert_eq!(tree.nodes[o1].particle_id, 1);
        assert_ne!(o0, o1, "particles 0 and 1 must NOT share an opponent node");
        tree.expand_node(
            o1,
            1,
            reg,
            &g_p1_work.state,
            &lp,
            g_p1_work.legal_action_bits(reg),
            0.0,
        );

        // Verify exact full priors (prior_count == 1, sum == 1.0) and isolation between O_0 and O_1.
        for &(oidx, exp_def) in &[(o0, strat), (o1, paimon)] {
            let mut sum_p = 0.0f32;
            let mut saw_own_card = false;
            let mut cur_e = tree.nodes[oidx].first_edge;
            while cur_e >= 0 {
                let e = &tree.edges[cur_e as usize];
                assert_eq!(e.prior_count, 1, "partitioned opp edges use exact prior");
                sum_p += e.prior;
                if e.key == SemanticMoveKey::pack(3, exp_def, 0, 0) {
                    saw_own_card = true;
                }
                cur_e = e.next_edge;
            }
            assert!(
                (sum_p - 1.0).abs() < 1e-4,
                "opp priors sum to 1.0 ({sum_p})"
            );
            assert!(
                saw_own_card,
                "expected particle's own hand card in opp node"
            );
        }
        let paimon_key = SemanticMoveKey::pack(3, paimon, 0, 0);
        let strat_key = SemanticMoveKey::pack(3, strat, 0, 0);
        assert!(!tree.has_edge_key(o0, paimon_key));
        assert!(!tree.has_edge_key(o1, strat_key));

        // Re-descending both particles yields strictly zero unseen opponent appends.
        let mut g_p0_re = g_p0;
        let mut g_p1_re = g_p1;
        let _ = tree.descend_from_root_edge_inner(
            reg,
            &mut g_p0_re,
            root_ei,
            0,
            1.5,
            &mut path,
            true,
            false,
            false,
            0,
            false,
            0.0,
            &mut stats,
        );
        let _ = tree.descend_from_root_edge_inner(
            reg,
            &mut g_p1_re,
            root_ei,
            1,
            1.5,
            &mut path,
            true,
            false,
            false,
            0,
            false,
            0.0,
            &mut stats,
        );
        assert_eq!(stats.opp_unseen_appended, 0);
    }

    #[test]
    fn observer_nodes_aggregate_across_particles_before_splitting_at_opp() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::Pyro, 4);
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 4);

        let root_bits = game.legal_action_bits(reg);
        let tune_act = (IDX_TUNE_BASE..IDX_DECLARE_END)
            .find(|&a| (root_bits >> a) & 1 != 0)
            .expect("tuning action must be legal");

        let mut tree = SoTree::new(0, 16);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei = tree.find_root_edge(tune_act).expect("tune edge exists");

        let mut path = Vec::new();
        let mut stats = SearchStats::default();
        let mut g0 = game;
        let r0 = tree
            .descend_from_root_edge_inner(
                reg, &mut g0, root_ei, 0, 1.5, &mut path, true, false, false, 0, false, 0.0,
                &mut stats,
            )
            .expect("p0 creates shared observer node");
        let obs_child = r0.0.expect("shared observer child");
        assert_eq!(tree.nodes[obs_child].particle_id, SHARED_PARTICLE);
        tree.expand_node(
            obs_child,
            0,
            reg,
            &g0.state,
            &lp,
            g0.legal_action_bits(reg),
            0.0,
        );
        tree.backup(&path, r0.1, 0.5);

        // Particle 1 traverses the exact SAME shared observer node (accumulating visits on root_ei).
        let mut g1 = game;
        let r1 = tree
            .descend_from_root_edge_inner(
                reg, &mut g1, root_ei, 1, 1.5, &mut path, true, false, false, 0, false, 0.0,
                &mut stats,
            )
            .expect("p1 reuses shared observer node");
        assert_eq!(path[0].1, root_ei);
        assert_eq!(path[1].0, obs_child);
        tree.backup(&path, r1.1, 0.25);
        assert_eq!(tree.edges[root_ei].visits, 2);

        // Force both particles to take DeclareEnd from the shared observer node -> splits into 2 opp nodes.
        let end_ei = {
            let mut cur = tree.nodes[obs_child].first_edge;
            let mut found = None;
            while cur >= 0 {
                if tree.edges[cur as usize].action_idx as usize == IDX_DECLARE_END {
                    found = Some(cur as usize);
                    break;
                }
                cur = tree.edges[cur as usize].next_edge;
            }
            found.expect("DeclareEnd exists on shared observer node")
        };
        let (rkey0, pid0) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, 0);
        let (rkey1, pid1) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, 1);
        let (o0, c0) = tree.get_or_insert_child(end_ei, rkey0, 1, pid0);
        let (o1, c1) = tree.get_or_insert_child(end_ei, rkey1, 1, pid1);
        assert!(c0 && c1 && o0 != o1);
        assert_eq!(tree.nodes[o0].particle_id, 0);
        assert_eq!(tree.nodes[o1].particle_id, 1);
    }

    #[test]
    fn opp_tuning_collapses_to_single_edge_while_observer_tuning_stays_split() {
        let reg = &REGISTRY_V2;
        let strat = reg.find_entity(332004).expect("332004 exists");
        let paimon = reg.find_entity(322001).expect("322001 exists");
        let liben = reg.find_entity(322008).expect("322008 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 1 };
        game.state.players[1].hands.clear();
        for (i, d) in [strat, paimon, liben].into_iter().enumerate() {
            game.state.players[1].hands.push(CardInst {
                uid: Uid(200 + i as u16),
                def_idx: d,
                ..CardInst::default()
            });
        }

        let mut lp = [-10.0f32; ACTION_SPACE_SIZE];
        lp[IDX_TUNE_BASE] = -3.0;
        lp[IDX_TUNE_BASE + 1] = -0.5; // highest-prior tuning card!
        lp[IDX_TUNE_BASE + 2] = -2.0;
        let bits = (1u128 << IDX_TUNE_BASE)
            | (1u128 << (IDX_TUNE_BASE + 1))
            | (1u128 << (IDX_TUNE_BASE + 2));

        // Opponent node (actor 1 != root actor 0): collapses all 3 tuning bits into 1 edge.
        let mut tree_opp = SoTree::new(0, 4);
        tree_opp.nodes.push(SoNode::new_with_particle(1, 0));
        tree_opp.expand_node(1, 1, reg, &game.state, &lp, bits, 0.0);
        let mut opp_edges = Vec::new();
        let mut cur = tree_opp.nodes[1].first_edge;
        while cur >= 0 {
            opp_edges.push(tree_opp.edges[cur as usize]);
            cur = tree_opp.edges[cur as usize].next_edge;
        }
        assert_eq!(
            opp_edges.len(),
            1,
            "all opp tuning must collapse into 1 edge"
        );
        assert_eq!(opp_edges[0].key, OPP_TUNE_COLLAPSED_KEY);
        assert_eq!(
            opp_edges[0].action_idx as usize,
            IDX_TUNE_BASE + 1,
            "collapsed opp tuning must retain highest-prior legal action index"
        );
        assert!((opp_edges[0].prior - 1.0).abs() < 1e-5);

        // Observer node (actor 0 == root actor 0): keeps distinct tuning cards separate!
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].hands.clear();
        for (i, d) in [strat, paimon, liben].into_iter().enumerate() {
            game.state.players[0].hands.push(CardInst {
                uid: Uid(300 + i as u16),
                def_idx: d,
                ..CardInst::default()
            });
        }
        let mut tree_obs = SoTree::new(0, 4);
        tree_obs.expand_node(0, 0, reg, &game.state, &lp, bits, 0.0);
        let mut obs_count = 0usize;
        let mut cur = tree_obs.nodes[0].first_edge;
        while cur >= 0 {
            obs_count += 1;
            cur = tree_obs.edges[cur as usize].next_edge;
        }
        assert_eq!(
            obs_count, 3,
            "observer tuning must NOT collapse distinct cards"
        );
    }

    #[test]
    fn st_ibi_pins_min_known_dice_within_total_budget() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            101,
        )
        .expect("valid test game");
        let opp = 1usize;
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[opp].active_char_uid = game.state.players[opp].characters[0].uid;

        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(2026);

        // Case 1: multimodal path (total_dice = 8, pinned sum = 5).
        game.state.players[opp].dice = DicePoolV2::EMPTY;
        game.state.players[opp].dice.add(DiceKind::Anemo, 8);
        let ev_mm = OppDeckEvidence {
            min_known_dice: [2, 0, 1, 2, 0, 0, 0, 0], // Omni=2, Hydro=1, Pyro=2
            ..OppDeckEvidence::default()
        };
        let pool_mm = OppLegalCardPool::build(reg, &game, 0, Some(&ev_mm), 0.0);
        for _ in 0..24 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_mm),
                true,
                &mut rng,
            );
            let d = det.state.players[opp].dice;
            assert_eq!(d.total(), 8);
            assert!(d.count_lane(0) >= 2, "Omni pin violated: {d:?}");
            assert!(d.count_lane(2) >= 1, "Hydro pin violated: {d:?}");
            assert!(d.count_lane(3) >= 2, "Pyro pin violated: {d:?}");
        }

        // Case 2: weighted low-dice path (total_dice = 3, pinned sum = 2).
        game.state.players[opp].dice = DicePoolV2::EMPTY;
        game.state.players[opp].dice.add(DiceKind::Anemo, 3);
        let ev_low = OppDeckEvidence {
            min_known_dice: [0, 1, 0, 1, 0, 0, 0, 0], // Cryo=1, Pyro=1
            ..OppDeckEvidence::default()
        };
        let pool_low = OppLegalCardPool::build(reg, &game, 0, Some(&ev_low), 0.0);
        for _ in 0..24 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_low),
                true,
                &mut rng,
            );
            let d = det.state.players[opp].dice;
            assert_eq!(d.total(), 3);
            assert!(d.count_lane(1) >= 1, "Cryo pin violated: {d:?}");
            assert!(d.count_lane(3) >= 1, "Pyro pin violated: {d:?}");
        }

        // Case 3: contradictory sum (10 > total_dice = 4) clears safely without overflowing total_dice.
        game.state.players[opp].dice = DicePoolV2::EMPTY;
        game.state.players[opp].dice.add(DiceKind::Anemo, 4);
        let ev_bad = OppDeckEvidence {
            min_known_dice: [3, 3, 2, 2, 0, 0, 0, 0],
            ..OppDeckEvidence::default()
        };
        let pool_bad = OppLegalCardPool::build(reg, &game, 0, Some(&ev_bad), 0.0);
        for _ in 0..16 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_bad),
                true,
                &mut rng,
            );
            assert_eq!(det.state.players[opp].dice.total(), 4);
        }
    }

    #[test]
    fn st_ibi_legend_hint_impossible_and_only_hand_slot() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            202,
        )
        .expect("valid test game");
        let opp = 1usize;
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[opp].active_char_uid = game.state.players[opp].characters[0].uid;
        // Ensure at least 4 hand cards for slot 2 testing.
        let fallback = reg.find_entity(332004).unwrap();
        while game.state.players[opp].hands.len() < 4 {
            let uid = game.state.alloc_uid();
            game.state.players[opp].hands.push(CardInst {
                uid,
                def_idx: fallback,
                ..CardInst::default()
            });
        }
        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(3030);
        let is_legend =
            |didx: DefIdx| (reg.entities[usize::from(didx)].tags & tag_bit::LEGEND) != 0;

        // Impossible: zero Arcane Legends anywhere in opp hand or pile.
        let ev_imp = OppDeckEvidence {
            legend_hint: OppLegendHint::Impossible,
            ..OppDeckEvidence::default()
        };
        let pool_imp = OppLegalCardPool::build(reg, &game, 0, Some(&ev_imp), 0.0);
        assert!(pool_imp.legend_already_seen);
        for _ in 0..32 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_imp),
                true,
                &mut rng,
            );
            for c in det.state.players[opp]
                .hands
                .as_slice()
                .iter()
                .chain(det.state.players[opp].pile.as_slice())
            {
                assert!(
                    !is_legend(c.def_idx),
                    "OppLegendHint::Impossible sampled a Legend card"
                );
            }
        }

        // OnlyHandSlot(2): Legends may appear ONLY at opp hand slot 2.
        let ev_slot = OppDeckEvidence {
            legend_hint: OppLegendHint::OnlyHandSlot(2),
            ..OppDeckEvidence::default()
        };
        let pool_slot = OppLegalCardPool::build(reg, &game, 0, Some(&ev_slot), 0.0);
        for _ in 0..32 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_slot),
                true,
                &mut rng,
            );
            for (s, hc) in det.state.players[opp].hands.as_slice().iter().enumerate() {
                if s != 2 {
                    assert!(
                        !is_legend(hc.def_idx),
                        "OnlyHandSlot(2) placed Legend at hand slot {s}"
                    );
                }
            }
            for pc in det.state.players[opp].pile.as_slice() {
                assert!(
                    !is_legend(pc.def_idx),
                    "OnlyHandSlot(2) placed Legend in pile"
                );
            }
        }

        // OnlyHandSlot(2) when slot 2 is already pinned to a non-legend card: never overwrite pin, 0 legends anywhere.
        let ev_pinned = OppDeckEvidence {
            known_hand_slots: vec![(2, vec![332004], false)],
            legend_hint: OppLegendHint::OnlyHandSlot(2),
            ..OppDeckEvidence::default()
        };
        let pool_pinned = OppLegalCardPool::build(reg, &game, 0, Some(&ev_pinned), 0.0);
        for _ in 0..24 {
            let det = sample_belief_determinization_with_pool(
                reg,
                &game,
                0,
                &belief,
                Some(&pool_pinned),
                true,
                &mut rng,
            );
            assert_eq!(det.state.players[opp].hands.as_slice()[2].def_idx, fallback);
            for c in det.state.players[opp]
                .hands
                .as_slice()
                .iter()
                .chain(det.state.players[opp].pile.as_slice())
            {
                assert!(
                    !is_legend(c.def_idx),
                    "pinned non-legend slot must forbid Legends across all unpinned slots"
                );
            }
        }
    }

    #[test]
    fn ood_tail_penalty_gate_thresholds() {
        assert!(ood_tail_penalty(-15.0, false, -14.0) < 0.0);
        assert_eq!(ood_tail_penalty(-15.0, false, -18.0), 0.0);
        assert_eq!(ood_tail_penalty(-15.0, true, -14.0), 0.0);
    }

    #[test]
    fn defensive_opp_lethal_guard_uses_depth3_budget() {
        assert_eq!(DEFENSIVE_LETHAL_MAX_DEPTH, 3);
        assert_eq!(DEFENSIVE_LETHAL_MAX_NODES, 160);
        assert_eq!(DEFENSIVE_LETHAL_PER_CAND_US, 1_500);
        assert_eq!(DEFENSIVE_LETHAL_TIME_CAP_MS, 12);

        // Verify pinned `min_known_dice` allows the guard to detect Diluc lethal on 3 HP
        // without leaking raw hidden dice when `evidence` is None.
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1301, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            404,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[0].characters[0].hp = 3;
        game.state.players[0].characters[1].hp = 0;
        game.state.players[0].characters[1].alive = false;
        game.state.players[0].characters[2].hp = 0;
        game.state.players[0].characters[2].alive = false;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::Pyro, 3);

        let belief = [0.0f32; PRIVILEGED_DIM];
        let cands = vec![(IDX_DECLARE_END, 0usize)];
        let no_ev = find_defensive_opp_lethal_candidates_with_evidence(
            reg, &game, 0, &belief, &cands, None, None,
        );
        assert_eq!(no_ev, vec![false], "must not leak raw hidden Pyro dice");

        let ev_known = OppDeckEvidence {
            min_known_dice: [0, 0, 0, 3, 0, 0, 0, 0], // 3 known Pyro dice
            ..OppDeckEvidence::default()
        };
        let with_ev = find_defensive_opp_lethal_candidates_with_evidence(
            reg,
            &game,
            0,
            &belief,
            &cands,
            None,
            Some(&ev_known),
        );
        assert_eq!(
            with_ev,
            vec![true],
            "3 known Pyro dice should flag Diluc Searing Onslaught lethal on 3 HP"
        );
    }

    #[test]
    fn adaptive_early_stop_reason_respects_mode_variance_and_blowout() {
        // Default mode ignores world_q_std and matches legacy early_high_conf / early_blowout rules.
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, Some(0.50), false),
            Some("early_high_conf")
        );
        assert_eq!(
            adaptive_early_stop_reason(96, 96, 0.23, 0.50, true, Some(0.05), false),
            None
        );
        assert_eq!(
            adaptive_early_stop_reason(256, 256, 0.45, 0.30, false, Some(0.50), false),
            Some("early_blowout")
        );

        // Adaptive mode suppresses early_high_conf under high inter-world variance (> 0.28).
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, Some(0.29), true),
            None
        );
        // Still allows early_high_conf when variance is moderate or unavailable.
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, Some(0.20), true),
            Some("early_high_conf")
        );
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, None, true),
            Some("early_high_conf")
        );

        // Adaptive mode triggers early_low_var when paired-CRN diff std < 0.12, visits >= 128,
        // q_gap > 0.22, and top-prior agrees (aligned with intra-phase `cand_done >= 128` gate).
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.23, 0.60, true, Some(0.11), true),
            Some("early_low_var")
        );
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.23, 0.60, false, Some(0.11), true),
            None
        );
        assert_eq!(
            adaptive_early_stop_reason(127, 128, 0.23, 0.60, true, Some(0.11), true),
            None
        );
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.23, 0.60, true, Some(0.12), true),
            None
        );

        // Blowout overrides high inter-world variance.
        assert_eq!(
            adaptive_early_stop_reason(256, 256, 0.45, 0.30, false, Some(0.50), true),
            Some("early_blowout")
        );
    }

    #[test]
    fn paired_crn_diff_std_ignores_action_gap_and_detects_disagreement() {
        let k = 8usize;
        let n_edges = 2usize;
        // Action 0 = +0.9, Action 1 = -0.9 on EVERY particle -> paired diff is constant +1.8, std = 0.0!
        let mut sum = vec![0.0f64; n_edges * k];
        let mut cnt = vec![1u32; n_edges * k];
        for p in 0..k {
            sum[p] = 0.9;
            sum[k + p] = -0.9;
        }
        let std_const = paired_crn_diff_std(&sum, &cnt, k, n_edges, 0, 1).expect("8 shared");
        assert!(std_const < 1e-6, "expected ~0.0, got {std_const}");
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 1.80, 0.95, true, Some(std_const), true),
            Some("early_high_conf")
        );

        // Flip half the particles -> massive true inter-world disagreement.
        for p in 0..(k / 2) {
            sum[p] = -0.9;
            sum[k + p] = 0.9;
        }
        let std_split = paired_crn_diff_std(&sum, &cnt, k, n_edges, 0, 1).expect("8 shared");
        assert!(
            std_split > 1.5,
            "expected high disagreement, got {std_split}"
        );
        assert_eq!(
            adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, Some(std_split), true),
            None
        );

        // Fewer than 6 shared particles -> None.
        cnt[5..k].fill(0);
        assert!(paired_crn_diff_std(&sum, &cnt, k, n_edges, 0, 1).is_none());
    }

    #[test]
    fn action_root_nucleus_root_min_keep_preserves_four_candidates_above_99pct() {
        let candidates: Vec<(usize, usize)> = (0..6).map(|i| (i, i)).collect();
        let mut root_lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
        // top1_p > 0.99 and remaining candidates each have p < 0.005.
        root_lp[0] = 0.0;
        root_lp[1] = -6.0;
        root_lp[2] = -6.5;
        root_lp[3] = -7.0;
        root_lp[4] = -8.0;
        root_lp[5] = -9.0;

        let sum_exp: f32 = (0..6).map(|i| root_lp[i].exp()).sum();
        let top1_p = root_lp[0].exp() / sum_exp;
        assert!(top1_p > 0.99, "expected top1_p > 0.99, got {top1_p}");

        assert_eq!(action_root_nucleus_keep(&candidates, &root_lp, 16, 2), 2);
        assert_eq!(action_root_nucleus_keep(&candidates, &root_lp, 16, 4), 4);
    }

    #[test]
    fn blind_det_preserves_is_revealed_without_evidence_and_clears_unpinned() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            77,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        let paimon = reg.find_entity(322001).expect("Paimon");
        let opp_hand = game.state.players[1].hands.as_mut_slice();
        assert!(opp_hand.len() >= 2);
        opp_hand[0].def_idx = paimon;
        opp_hand[0].is_revealed = true;
        opp_hand[0].not_initial = true;
        // Mark slot 1 also revealed on input ONLY to verify unpinned slots explicitly clear it
        // when we construct a pool with only slot 0 pinned.
        let mut pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
        assert!(
            pool.known_hand_slots
                .iter()
                .any(|&(s, ref ds, ni, rev)| s == 0 && ds == &[paimon] && ni && rev),
            "revealed opponent hand slot must be pinned even when evidence == None"
        );
        // Simulate stale `is_revealed = true` on unpinned slot 1 in source game.
        game.state.players[1].hands.as_mut_slice()[1].is_revealed = true;
        pool.known_hand_slots.retain(|&(s, _, _, _)| s == 0);
        let belief = [0.0f32; PRIVILEGED_DIM];
        let mut rng = MinStdRng::new(12345);
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool),
            true,
            &mut rng,
        );
        let det_hand = det.state.players[1].hands.as_slice();
        assert_eq!(det_hand[0].def_idx, paimon);
        assert!(det_hand[0].is_revealed);
        assert!(det_hand[0].not_initial);
        assert!(
            !det_hand[1].is_revealed,
            "unpinned sampled hand slot must explicitly clear is_revealed"
        );
        for pc in det.state.players[1].pile.as_slice() {
            assert!(!pc.is_revealed, "pile cards must have is_revealed=false");
        }
    }

    #[test]
    fn double_element_opp_dice_sampler_does_not_leak_active_elem_into_standby() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        // Double Pyro (Diluc 1301, Bennett 1303) + Hydro (Xingqiu 1202), active = slot 1 (Bennett, Pyro)
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1301, 1303, 1202],
            &cards,
            GameConfigV2::default(),
            99,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[1].active_char_uid = game.state.players[1].characters[1].uid;
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

        // Belief strongly favors Pyro (index 2 -> elem 3) and zero on Hydro (index 1 -> elem 2).
        // With the bug, slot 0 (Pyro) was pushed to standby_elems while active_elem was still 0,
        // giving Pyro a bogus standby bonus instead of the active bonus (+0.65 vs +0.35).
        // Here we verify directly via high-sample average dice count: active Pyro must dominate
        // significantly over Hydro (slot 2) and Cryo/others.
        let mut belief = [0.0f32; PRIVILEGED_DIM];
        belief[2] = 0.0; // equal belief weights so only +0.65 active vs +0.35 standby applies
        let mut rng = MinStdRng::new(2026);
        let mut pyro_sum = 0u64;
        let mut hydro_sum = 0u64;
        for _ in 0..400 {
            let det = sample_belief_determinization_with_pool(
                reg, &game, 0, &belief, None, false, &mut rng,
            );
            pyro_sum += u64::from(
                det.state.players[1]
                    .dice
                    .count_lane(DiceKind::Pyro as usize),
            );
            hydro_sum += u64::from(
                det.state.players[1]
                    .dice
                    .count_lane(DiceKind::Hydro as usize),
            );
        }
        assert!(
            pyro_sum > hydro_sum + 150,
            "active slot 1 Pyro ({pyro_sum}) must strongly beat standby Hydro ({hydro_sum})"
        );
    }

    #[test]
    fn def_guard_unchecked_on_timeout_never_returns_verified_safe() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1301, 1501, 1601],
            &cards,
            [1301, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[0].characters[0].hp = 3;
        game.state.players[0].characters[1].hp = 0;
        game.state.players[0].characters[1].alive = false;
        game.state.players[0].characters[2].hp = 0;
        game.state.players[0].characters[2].alive = false;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        let belief = [0.0f32; PRIVILEGED_DIM];
        let cands = vec![(IDX_DECLARE_END, 0usize), (IDX_SKILL_BASE, 1usize)];
        let expired = Instant::now().checked_sub(Duration::from_secs(1));
        let (verdicts, checked, timed_out) = find_defensive_opp_lethal_candidates_tracked(
            reg, &game, 0, &belief, &cands, expired, None,
        );
        assert_eq!(checked, 0);
        assert_eq!(timed_out, 2);
        assert_eq!(
            verdicts,
            vec![
                DefGuardVerdict::Unchecked(UncheckedReason::TimedOut),
                DefGuardVerdict::Unchecked(UncheckedReason::TimedOut),
            ]
        );
    }

    #[test]
    fn world_q_std_populated_after_normal_halving_to_single_survivor() {
        struct DisagreeEval {
            a0: usize,
            a1: usize,
            call: std::cell::Cell<usize>,
        }
        impl SearchEvaluator for DisagreeEval {
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[i] = if mask[i] > 0.5 {
                        -10.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                out[self.a0] = -0.1;
                out[self.a1] = -0.12;
                out[ACTION_SPACE_SIZE] = 0.0;
                out
            }

            fn eval_leaves(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let c = self.call.get();
                let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
                for b in 0..bsz {
                    let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                    for i in 0..ACTION_SPACE_SIZE {
                        row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                            -2.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    // Deterministic pseudo-random spread across batch slots & calls so
                    // paired CRN diffs vary across particles.
                    let mix = ((c * 31 + b * 17 + 7) % 11) as f32;
                    row[ACTION_SPACE_SIZE] = (mix / 5.0) - 1.0;
                }
                self.call.set(c + 1);
                out
            }

            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_vec: &[f32],
                _mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
            }
        }

        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
        let bits = game.legal_action_bits(reg);
        let legal: Vec<usize> = (0..ACTION_SPACE_SIZE)
            .filter(|&i| (bits >> i) & 1 != 0)
            .collect();
        assert!(legal.len() >= 2);
        let eval = DisagreeEval {
            a0: legal[0],
            a1: legal[1],
            call: std::cell::Cell::new(0),
        };
        let cfg = BeliefSearchConfig {
            num_worlds: 8,
            sims_per_world: 4,
            max_considered_actions: 2,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_blind_detailed_with_eval(
            reg, &game, &eval, cfg, 7, None, None, None,
        );
        assert_eq!(dec.stats.stop_reason, "budget");
        assert!(
            dec.stats.world_q_std > 0.0,
            "expected world_q_std > 0.0 after halving to 1 survivor, got {}",
            dec.stats.world_q_std
        );
    }

    #[test]
    fn final_selection_keeps_both_finalists_so_dro_beta_is_reachable() {
        use std::cell::RefCell;
        use std::collections::HashMap;

        struct ParticleSpreadEval {
            a0: usize,
            a1: usize,
            obs_stride: usize,
            diff_idx: usize,
            a0_diff_val: f32,
            /// Maps each distinct `a0` obs hash to a fixed particle outcome in `{-0.90, +0.80}`.
            a0_vals: RefCell<HashMap<u64, f32>>,
        }
        impl ParticleSpreadEval {
            fn obs_key(slice: &[f32]) -> u64 {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for &v in slice {
                    h ^= v.to_bits() as u64;
                    h = h.wrapping_mul(0x1000_0000_01b3);
                }
                h
            }
        }
        impl SearchEvaluator for ParticleSpreadEval {
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[i] = if mask[i] > 0.5 {
                        -20.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                // Give `a0` a slight prior advantage so risk-neutral search picks `a0`,
                // while high `dro_beta` flips to steady `a1` inside Final Selection.
                out[self.a0] = -0.01;
                out[self.a1] = -0.011;
                out[ACTION_SPACE_SIZE] = 0.0;
                out
            }

            fn eval_leaves(
                &self,
                obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
                let stride = self.obs_stride;
                let mut a0_vals = self.a0_vals.borrow_mut();
                for b in 0..bsz {
                    let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                    let row_mask = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                    for i in 0..ACTION_SPACE_SIZE {
                        row[i] = if row_mask[i] > 0.5 {
                            -2.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    let slice = &obs[b * stride..(b + 1) * stride];
                    if (slice[self.diff_idx] - self.a0_diff_val).abs() < 1e-6 {
                        let key = Self::obs_key(slice);
                        let n = a0_vals.len();
                        let val = *a0_vals
                            .entry(key)
                            .or_insert_with(|| if n.is_multiple_of(2) { -0.90 } else { 0.80 });
                        row[ACTION_SPACE_SIZE] = val;
                    } else {
                        row[ACTION_SPACE_SIZE] = 0.0;
                    }
                }
                out
            }

            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_vec: &[f32],
                _mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
            }
        }

        let reg = &REGISTRY_V2;
        let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
            reg,
            "meta",
            retaim_core::deck_pool::EMBEDDED_META_TOML,
        )
        .expect("meta");
        let opp_deck = pool
            .decks
            .iter()
            .find(|d| d.characters != pool.decks[0].characters)
            .expect("distinct opponent trio in meta pool");
        let mut game = GameV2::new_game(
            reg,
            pool.decks[0].characters,
            &pool.decks[0].cards,
            opp_deck.characters,
            &opp_deck.cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
        let bits = game.legal_action_bits(reg);
        let legal: Vec<usize> = (0..ACTION_SPACE_SIZE)
            .filter(|&i| (bits >> i) & 1 != 0)
            .collect();
        // Pick a non-fast UseSkill (3..7) vs DeclareEnd (67) so opp acts immediately after both.
        let a_hi_var = legal
            .iter()
            .copied()
            .find(|&a| (3..7).contains(&a))
            .unwrap_or(legal[0]);
        let a_steady = retaim_core::action::IDX_DECLARE_END;
        assert!((bits >> a_steady) & 1 != 0);

        let mut g0 = game;
        g0.step_rl(
            reg,
            retaim_core::action::Action::from_index(a_hi_var, false).unwrap(),
        );
        let mut g1 = game;
        g1.step_rl(
            reg,
            retaim_core::action::Action::from_index(a_steady, false).unwrap(),
        );
        // Find an obs slot that differs between `g0` and `g1` (e.g., opp_declared_end flag).
        let stride = retaim_core::encoder::ACTOR_OBS_DIM;
        let mut obs0 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
        let mut tok0 = [0i32; retaim_core::encoder::NUM_ENTITY_TOKENS];
        let mut eq0 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
        let mut obs1 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
        let mut tok1 = [0i32; retaim_core::encoder::NUM_ENTITY_TOKENS];
        let mut eq1 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
        retaim_core::encoder::encode_actor_features(
            reg,
            &g0.state,
            &[],
            1,
            &mut obs0,
            &mut tok0,
            &mut eq0,
        );
        retaim_core::encoder::encode_actor_features(
            reg,
            &g1.state,
            &[],
            1,
            &mut obs1,
            &mut tok1,
            &mut eq1,
        );
        let (diff_idx, a0_diff_val) = obs0
            .iter()
            .zip(obs1.iter())
            .enumerate()
            .find(|(_, (x, y))| (*x - *y).abs() > 1e-4)
            .map(|(i, (x, _))| (i, *x))
            .expect("g0 and g1 must differ in opp actor obs");

        let run = |dro_beta: f32| {
            let eval = ParticleSpreadEval {
                a0: a_hi_var,
                a1: a_steady,
                obs_stride: stride,
                diff_idx,
                a0_diff_val,
                a0_vals: RefCell::new(HashMap::new()),
            };
            let cfg = BeliefSearchConfig {
                num_worlds: 8,
                sims_per_world: 16,
                max_considered_actions: 2,
                dro_beta,
                ..BeliefSearchConfig::default()
            };
            belief_puct_search_blind_detailed_with_eval(
                reg, &game, &eval, cfg, 11, None, None, None,
            )
        };
        let dec_neutral = run(0.0);
        let dec_dro = run(10.0);
        assert_eq!(dec_neutral.stats.stop_reason, "budget");
        assert_eq!(dec_dro.stats.stop_reason, "budget");
        assert_ne!(
            dec_neutral.action_idx, dec_dro.action_idx,
            "both finalists must reach Final Selection so dro_beta flips the choice (neutral={}, dro={})",
            dec_neutral.action_idx, dec_dro.action_idx
        );
    }

    #[test]
    fn deadband_trim_fires_only_when_winning_not_losing() {
        use retaim_core::encoder::{MY_CHARS_TOK_START, NUM_ENTITY_TOKENS};

        struct ConstSeatEval {
            root_v: f32,
            root_char_toks: [i32; 3],
        }
        impl SearchEvaluator for ConstSeatEval {
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[i] = if mask[i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                out[ACTION_SPACE_SIZE] = self.root_v;
                out
            }

            fn eval_leaves(
                &self,
                _obs: &[f32],
                tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
                for b in 0..bsz {
                    let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                    let row_mask = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                    for i in 0..ACTION_SPACE_SIZE {
                        row[i] = if row_mask[i] > 0.5 {
                            -1.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    let base = b * NUM_ENTITY_TOKENS + MY_CHARS_TOK_START;
                    let is_root_seat = tok[base..base + 3] == self.root_char_toks;
                    row[ACTION_SPACE_SIZE] = if is_root_seat {
                        self.root_v
                    } else {
                        -self.root_v
                    };
                }
                out
            }

            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_vec: &[f32],
                _mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
            }
        }

        let reg = &REGISTRY_V2;
        let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
            reg,
            "meta",
            retaim_core::deck_pool::EMBEDDED_META_TOML,
        )
        .expect("meta");
        let opp_deck = pool
            .decks
            .iter()
            .find(|d| d.characters != pool.decks[0].characters)
            .expect("distinct opponent trio in meta pool");
        let mut game = GameV2::new_game(
            reg,
            pool.decks[0].characters,
            &pool.decks[0].cards,
            opp_deck.characters,
            &opp_deck.cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].hands.clear();
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
        let mut obs0 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
        let mut tok0 = [0i32; NUM_ENTITY_TOKENS];
        let mut eq0 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
        retaim_core::encoder::encode_actor_features(
            reg,
            &game.state,
            &[],
            0,
            &mut obs0,
            &mut tok0,
            &mut eq0,
        );
        let mut obs1 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
        let mut tok1 = [0i32; NUM_ENTITY_TOKENS];
        let mut eq1 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
        game.state.waiting = WaitingV2::Action { who: 1 };
        retaim_core::encoder::encode_actor_features(
            reg,
            &game.state,
            &[],
            0,
            &mut obs1,
            &mut tok1,
            &mut eq1,
        );
        game.state.waiting = WaitingV2::Action { who: 0 };
        let root_char_toks: [i32; 3] = tok0[MY_CHARS_TOK_START..MY_CHARS_TOK_START + 3]
            .try_into()
            .unwrap();
        let opp_char_toks: [i32; 3] = tok1[MY_CHARS_TOK_START..MY_CHARS_TOK_START + 3]
            .try_into()
            .unwrap();
        assert_ne!(root_char_toks, opp_char_toks);

        let cfg = BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 16,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };

        let win_dec = belief_puct_search_blind_detailed_with_eval(
            reg,
            &game,
            &ConstSeatEval {
                root_v: 0.98,
                root_char_toks,
            },
            cfg.clone(),
            11,
            None,
            None,
            None,
        );
        let lose_dec = belief_puct_search_blind_detailed_with_eval(
            reg,
            &game,
            &ConstSeatEval {
                root_v: -0.98,
                root_char_toks,
            },
            cfg,
            11,
            None,
            None,
            None,
        );
        assert_eq!(win_dec.stats.stop_reason, "deadband_trim");
        assert_ne!(lose_dec.stats.stop_reason, "deadband_trim");
        assert!(
            lose_dec.sims_used > win_dec.sims_used,
            "losing search ({}) must keep full budget vs deadband-trimmed winning search ({})",
            lose_dec.sims_used,
            win_dec.sims_used
        );
    }

    #[test]
    fn belief_hand_order_shuffles_pile_suffix_across_seeds() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        let pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
        let mut belief = [0.0f32; PRIVILEGED_DIM];
        // Strong monotonic belief gradient across threat buckets so an unshuffled pile suffix
        // would always place the highest-weighted cards at the front of the draw pile.
        for bi in 0..NUM_THREAT_BUCKETS {
            belief[32 + bi] = if bi % 2 == 0 { 4.0 } else { -4.0 };
        }
        let prepped = precompute_weighted_slots(&pool, &belief, true);
        let pref = (prepped.0.as_slice(), prepped.1.as_deref());
        let mut first_pile_defs: Vec<DefIdx> = Vec::new();
        for seed in 1u32..=12 {
            let mut rng = MinStdRng::new(seed * 9973);
            let det = sample_belief_determinization_with_prepped(
                reg,
                &game,
                0,
                &belief,
                Some(&pool),
                Some(pref),
                true,
                &mut rng,
            );
            first_pile_defs.push(det.state.players[1].pile.as_slice()[0].def_idx);
        }
        let unique: std::collections::HashSet<DefIdx> = first_pile_defs.into_iter().collect();
        assert!(
            unique.len() >= 3,
            "pile suffix should be uniformly shuffled across seeds, saw only {} distinct top cards",
            unique.len()
        );
    }

    #[test]
    fn opp_legal_pool_uses_initial_char_ids_across_form_change() {
        let reg = &REGISTRY_V2;
        let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
        // Furina-Columbina-Lauma is deck 0 in builtin_v73 (contains Furina 1211).
        let furina_deck = pool
            .decks
            .iter()
            .find(|d| d.characters.contains(&1211))
            .expect("builtin_v73 contains a Furina (1211) deck");
        let mut game = GameV2::new_game(
            reg,
            pool.decks[1].characters,
            &pool.decks[1].cards,
            furina_deck.characters,
            &furina_deck.cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };

        let before = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
        assert!(
            before.posterior.n_exact_templates() > 0,
            "expected exact templates for Furina team before form change"
        );
        // Simulate Furina form change (`1211 -> 1212`) on opponent's runtime `CharInst.def_idx`.
        let pneuma_idx = reg.find_char(1212).expect("Furina Pneuma 1212 exists");
        let slot = game.state.players[1]
            .initial_char_ids
            .iter()
            .position(|&id| id == 1211)
            .unwrap();
        game.state.players[1].characters[slot].def_idx = pneuma_idx;

        let after = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
        assert_eq!(
            after.posterior.n_exact_templates(),
            before.posterior.n_exact_templates(),
            "form change must NOT collapse OppDeckPosterior exact templates"
        );
    }

    #[test]
    fn expected_dice_from_belief_subtracts_pinned_lanes() {
        // Belief expects 2 Omni (`belief[7]=0.5 -> 2.0`) and 2 Pyro (`belief[2]=0.5 -> 2.0`).
        // With 2 Omni already pinned (`pinned[0]=2`), the remaining 2 dice must allocate to Pyro,
        // NOT double-count Omni!
        let mut belief = [0.0f32; PRIVILEGED_DIM];
        belief[2] = 0.5; // Pyro (lane 3)
        belief[7] = 0.5; // Omni (lane 0)
        let mut pinned = [0u8; 8];
        pinned[0] = 2; // 2 Omni already pinned
        let rem_pool = expected_dice_from_belief(2, &belief, pinned);
        assert_eq!(rem_pool.count(DiceKind::OmniOrAligned), 0);
        assert_eq!(rem_pool.count(DiceKind::Pyro), 2);
        assert_eq!(rem_pool.total(), 2);
    }

    #[test]
    fn sample_belief_det_small_dice_subtracts_pinned_counts() {
        let reg = &retaim_core::REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            retaim_core::v2::state::GameConfigV2::default(),
            7,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 3);

        // Belief predicts 1 Omni (0.25*4=1.0) and 2 Pyro (0.5*4=2.0).
        // With 1 Omni already pinned, remaining 2 dice should overwhelmingly be Pyro,
        // not double-counting Omni.
        let mut belief = [0.0f32; PRIVILEGED_DIM];
        belief[2] = 0.5; // Pyro (lane 3)
        belief[7] = 0.25; // Omni (lane 0)
        let mut pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
        pool.min_known_dice = [0u8; 8];
        pool.min_known_dice[0] = 1; // 1 Omni pinned

        let mut rng = MinStdRng::new(12345);
        let mut total_omni = 0u32;
        let mut total_pyro = 0u32;
        for _ in 0..200 {
            let det = sample_belief_determinization_with_prepped(
                reg,
                &game,
                0,
                &belief,
                Some(&pool),
                None,
                true,
                &mut rng,
            );
            total_omni += u32::from(det.state.players[1].dice.count(DiceKind::OmniOrAligned));
            total_pyro += u32::from(det.state.players[1].dice.count(DiceKind::Pyro));
        }
        // Only the 200 pinned Omni dice should appear (+ tiny ~0.005 epsilon noise).
        assert!(total_omni <= 210, "expected ~200 omni, got {total_omni}");
        assert!(total_pyro >= 380, "expected ~400 pyro, got {total_pyro}");
    }

    #[test]
    fn chi2_rpo_policy_simplex_and_temperature_limits() {
        let q = [0.8f32, 0.2, -0.5, 0.1];
        let p = [0.25f32, 0.35, 0.20, 0.20];
        let mut out_mid = [0.0f32; 4];
        assert!(solve_chi2_rpo_policy(&q, &p, 0.5, &mut out_mid));
        let s: f32 = out_mid.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "sum={s}");
        assert!(out_mid.iter().all(|&v| v >= 0.0));
        assert!(out_mid[0] > p[0] && out_mid[2] < p[2]);

        // Small lambda concentrates strictly on the highest-Q action.
        let mut out_sharp = [0.0f32; 4];
        assert!(solve_chi2_rpo_policy(&q, &p, 0.05, &mut out_sharp));
        assert!((out_sharp[0] - 1.0).abs() < 1e-5, "sharp={out_sharp:?}");

        // Huge lambda converges back to the prior `p`.
        let mut out_soft = [0.0f32; 4];
        assert!(solve_chi2_rpo_policy(&q, &p, 1e4, &mut out_soft));
        for i in 0..4 {
            assert!(
                (out_soft[i] - p[i]).abs() < 1e-3,
                "soft[{i}]={} vs {}",
                out_soft[i],
                p[i]
            );
        }
    }

    #[test]
    fn sde_erm_finalist_penalty_gates_and_penalizes_variance() {
        let k = 8usize;
        let n_edges = 2usize;
        let mut pq_sum = vec![0.0f64; n_edges * k];
        let mut pq_sum2 = vec![0.0f64; n_edges * k];
        let mut pq_cnt = vec![10u32; n_edges * k];
        for p in 0..k {
            // Edge 0: constant Q=0.0 across particles (zero variance).
            pq_sum[p] = 0.0;
            pq_sum2[p] = 0.0;
            // Edge 1: polarized +0.8 / -0.8 across particles (high cross-particle variance).
            let q = if p % 2 == 0 { 0.8 } else { -0.8 };
            pq_sum[k + p] = q * 10.0;
            pq_sum2[k + p] = q * q * 10.0;
        }
        // dro_beta == 0 is a strict no-op.
        assert_eq!(
            compute_sde_erm_finalist_penalties(&pq_sum, &pq_sum2, &pq_cnt, k, n_edges, 0, 1, 0.0),
            [0.0, 0.0]
        );
        // dro_beta > 0 penalizes high-variance edge 1 strictly more than edge 0.
        let pens =
            compute_sde_erm_finalist_penalties(&pq_sum, &pq_sum2, &pq_cnt, k, n_edges, 0, 1, 1.0);
        assert!(pens[0].abs() < 1e-6 && pens[1] < -0.1, "pens={pens:?}");
        // Low visit count (< 8) gates strictly off.
        pq_cnt[0] = 7;
        assert_eq!(
            compute_sde_erm_finalist_penalties(&pq_sum, &pq_sum2, &pq_cnt, k, n_edges, 0, 1, 1.0),
            [0.0, 0.0]
        );
    }

    /// Completely unpruned, no-POR, no-TT, unbounded-nodes exhaustive reference DFS
    /// used strictly to differentially verify 0 false negatives & 0 false positives of A5.
    fn exhaustive_ref_choose_active(
        reg: &RegistryV2,
        game: &GameV2,
        observer: u8,
        chooser: u8,
        rem_depth: usize,
        p0_pile: usize,
        p1_pile: usize,
        rng_before: RngV2,
    ) -> bool {
        let cb = game.legal_action_bits(reg);
        if cb == 0 {
            return false;
        }
        let is_opp = chooser != observer;
        let mut scan = cb;
        while scan != 0 {
            let c_idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let Some(ca) = Action::from_index(c_idx, true) else {
                if is_opp {
                    return false;
                }
                continue;
            };
            let mut next = *game;
            next.step_rl(reg, ca);
            if next.state.players[0].pile.len() != p0_pile
                || next.state.players[1].pile.len() != p1_pile
            {
                if is_opp {
                    return false;
                }
                continue;
            }
            if next.state.is_terminal() {
                let win_ok = next.state.winner == observer
                    && (next.state.rng == rng_before
                        || verify_rng_invariant_1ply_win(
                            reg, game, ca, observer, p0_pile, p1_pile, rng_before,
                        ));
                if is_opp && !win_ok {
                    return false;
                }
                if !is_opp && win_ok {
                    return true;
                }
                continue;
            }
            if next.state.rng != rng_before {
                if is_opp {
                    return false;
                }
                continue;
            }
            let wins = match next.state.waiting {
                WaitingV2::ChooseActive { who, .. } => exhaustive_ref_choose_active(
                    reg, &next, observer, who, rem_depth, p0_pile, p1_pile, rng_before,
                ),
                WaitingV2::Action { who } if who == observer && rem_depth > 0 => {
                    exhaustive_ref_lethal_dfs(reg, &next, observer, rem_depth).is_some()
                }
                _ => false,
            };
            if is_opp && !wins {
                return false;
            }
            if !is_opp && wins {
                return true;
            }
        }
        is_opp
    }

    fn exhaustive_ref_lethal_dfs(
        reg: &RegistryV2,
        game: &GameV2,
        observer: u8,
        rem_depth: usize,
    ) -> Option<usize> {
        if rem_depth == 0
            || !matches!(game.state.waiting, WaitingV2::Action { who } if who == observer)
        {
            return None;
        }
        let opp = ((observer & 1) ^ 1) as usize;
        let opp_declared_end = game.state.players[opp].declared_end;
        let bits = game.legal_action_bits(reg);
        let p0_pile = game.state.players[0].pile.len();
        let p1_pile = game.state.players[1].pile.len();
        let rng_before = game.state.rng;
        let mut scan = bits;
        while scan != 0 {
            let idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if idx == IDX_DECLARE_END && !opp_declared_end {
                continue;
            }
            let Some(act) = Action::from_index(idx, false) else {
                continue;
            };
            let mut next = *game;
            next.step_rl(reg, act);
            if next.state.players[0].pile.len() != p0_pile
                || next.state.players[1].pile.len() != p1_pile
            {
                continue;
            }
            if next.state.is_terminal() {
                if next.state.winner == observer
                    && (next.state.rng == rng_before
                        || verify_rng_invariant_1ply_win(
                            reg, game, act, observer, p0_pile, p1_pile, rng_before,
                        ))
                {
                    return Some(idx);
                }
                continue;
            }
            if next.state.rng != rng_before {
                continue;
            }
            let wins = match next.state.waiting {
                WaitingV2::ChooseActive { who, .. } => exhaustive_ref_choose_active(
                    reg,
                    &next,
                    observer,
                    who,
                    rem_depth - 1,
                    p0_pile,
                    p1_pile,
                    rng_before,
                ),
                WaitingV2::Action { who } if who == observer && rem_depth > 1 => {
                    exhaustive_ref_lethal_dfs(reg, &next, observer, rem_depth - 1).is_some()
                }
                _ => false,
            };
            if wins {
                return Some(idx);
            }
        }
        None
    }

    fn make_hand_card(reg: &RegistryV2, game: &mut GameV2, oid: u32) -> CardInst {
        let didx = reg
            .find_entity(oid)
            .unwrap_or_else(|| panic!("missing entity {oid}"));
        let uid = game.state.alloc_uid();
        CardInst {
            uid,
            def_idx: didx,
            uninit_vars: false,
            vars: retaim_core::v2::primitives::compute_inserted_vars(
                reg.entities[usize::from(didx)].var_configs,
                None,
                &[],
                false,
            ),
            ..CardInst::default()
        }
    }

    #[test]
    fn lethal_dfs_por_cdcl_matches_exhaustive_reference_with_zero_false_negatives() {
        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];

        // Build a diverse suite of synthetic combat puzzles (lethal & near-lethal)
        // at depth 4 where unbounded exhaustive DFS finishes instantaneously.
        let mut cases: Vec<(&str, GameV2, usize)> = Vec::new();

        // 1. 3-ply: Tune 2 distinct cards -> Diluc Searing Onslaught (3 Pyro) kills 3-HP opp.
        {
            let mut g = GameV2::new_game(
                reg,
                [1301, 1101, 1201],
                &deck,
                [1401, 1501, 1601],
                &deck,
                GameConfigV2::default(),
                101,
            )
            .unwrap();
            g.state.phase = PhaseKind::Action;
            g.state.waiting = WaitingV2::Action { who: 0 };
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
            g.state.players[1].characters[0].hp = 3;
            g.state.players[1].characters[1].alive = false;
            g.state.players[1].characters[1].hp = 0;
            g.state.players[1].characters[2].alive = false;
            g.state.players[1].characters[2].hp = 0;
            g.state.players[0].dice = DicePoolV2::EMPTY;
            g.state.players[0].dice.add(DiceKind::Pyro, 1);
            g.state.players[0].dice.add(DiceKind::Cryo, 1);
            g.state.players[0].dice.add(DiceKind::Hydro, 1);
            g.state.players[0].hands.clear();
            for oid in [332004u32, 332004, 333008, 332006] {
                let c = make_hand_card(reg, &mut g, oid);
                g.state.players[0].hands.push(c);
            }
            g.state.players[0].invalidate_listen();
            cases.push(("2_tune_dup_and_distinct_lethal", g, 3));

            // 2. Near-lethal (4 HP vs 3 DMG skill): must return None in both!
            let mut g_miss = g;
            g_miss.state.players[1].characters[0].hp = 4;
            cases.push(("2_tune_near_lethal_miss", g_miss, 3));
        }

        // 3. 4-ply: Leave it to Me! -> Switch to Diluc -> Tune 1 -> Searing Onslaught lethal.
        {
            let mut g = GameV2::new_game(
                reg,
                [1101, 1301, 1201],
                &deck,
                [1401, 1501, 1601],
                &deck,
                GameConfigV2::default(),
                102,
            )
            .unwrap();
            g.state.phase = PhaseKind::Action;
            g.state.waiting = WaitingV2::Action { who: 0 };
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
            g.state.players[1].characters[0].hp = 3;
            g.state.players[1].characters[1].alive = false;
            g.state.players[1].characters[1].hp = 0;
            g.state.players[1].characters[2].alive = false;
            g.state.players[1].characters[2].hp = 0;
            g.state.players[0].dice = DicePoolV2::EMPTY;
            g.state.players[0].dice.add(DiceKind::Pyro, 2);
            g.state.players[0].dice.add(DiceKind::Hydro, 1);
            g.state.players[0].dice.add(DiceKind::Geo, 1);
            g.state.players[0].hands.clear();
            for oid in [332005u32, 333008, 332006] {
                let c = make_hand_card(reg, &mut g, oid);
                g.state.players[0].hands.push(c);
            }
            g.state.players[0].invalidate_listen();
            cases.push(("fast_switch_tune_skill_4ply", g, 4));
        }

        // 4. Board with DiscardOrTuneCard listener support (322026) — verifies POR auto-disables cleanly.
        {
            let mut g = GameV2::new_game(
                reg,
                [1301, 1101, 1201],
                &deck,
                [1401, 1501, 1601],
                &deck,
                GameConfigV2::default(),
                103,
            )
            .unwrap();
            g.state.phase = PhaseKind::Action;
            g.state.waiting = WaitingV2::Action { who: 0 };
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
            g.state.players[1].characters[0].hp = 3;
            g.state.players[1].characters[1].alive = false;
            g.state.players[1].characters[1].hp = 0;
            g.state.players[1].characters[2].alive = false;
            g.state.players[1].characters[2].hp = 0;
            g.state.players[0].dice = DicePoolV2::EMPTY;
            g.state.players[0].dice.add(DiceKind::Pyro, 1);
            g.state.players[0].dice.add(DiceKind::Cryo, 2);
            g.state.players[0].hands.clear();
            for oid in [332004u32, 333008, 332006] {
                let c = make_hand_card(reg, &mut g, oid);
                g.state.players[0].hands.push(c);
            }
            if let Some(sup_def) = reg.find_entity(322026) {
                let uid = g.state.alloc_uid();
                g.state.players[0]
                    .supports
                    .push(retaim_core::v2::state::SupportInst {
                        uid,
                        def_idx: sup_def,
                        vars: retaim_core::v2::primitives::compute_inserted_vars(
                            reg.entities[usize::from(sup_def)].var_configs,
                            None,
                            &[],
                            false,
                        ),
                        ..retaim_core::v2::state::SupportInst::default()
                    });
            }
            g.state.players[0].invalidate_listen();
            assert!(
                has_tune_side_effect_listener(reg, &g.state, 0),
                "support 322026 must be detected as a tune side-effect listener"
            );
            cases.push(("discard_or_tune_listener_board", g, 3));
        }

        // 5. 0-dice dead-end (no 0-cost lethal): must prove dead immediately and match ref.
        {
            let mut g = GameV2::new_game(
                reg,
                [1301, 1101, 1201],
                &deck,
                [1401, 1501, 1601],
                &deck,
                GameConfigV2::default(),
                104,
            )
            .unwrap();
            g.state.phase = PhaseKind::Action;
            g.state.waiting = WaitingV2::Action { who: 0 };
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
            g.state.players[0].dice = DicePoolV2::EMPTY;
            g.state.players[0].hands.clear();
            g.state.players[0].invalidate_listen();
            cases.push(("zero_dice_dead_end", g, 4));
        }

        // 6. ∀ ChooseActive forced lethal (2 alive 1-HP opp chars, opp declared end, Diluc 6 Pyro dice).
        {
            let mut g = GameV2::new_game(
                reg,
                [1301, 1101, 1201],
                &deck,
                [1401, 1501, 1601],
                &deck,
                GameConfigV2::default(),
                105,
            )
            .unwrap();
            g.state.phase = PhaseKind::Action;
            g.state.waiting = WaitingV2::Action { who: 0 };
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
            g.state.players[1].declared_end = true;
            g.state.players[1].characters[0].hp = 2;
            g.state.players[1].characters[1].hp = 2;
            g.state.players[1].characters[2].alive = false;
            g.state.players[1].characters[2].hp = 0;
            g.state.players[0].dice = DicePoolV2::EMPTY;
            g.state.players[0].dice.add(DiceKind::Pyro, 5);
            g.state.players[0].dice.add(DiceKind::Cryo, 1);
            g.state.players[0].hands.clear();
            let c = make_hand_card(reg, &mut g, 333008);
            g.state.players[0].hands.push(c);
            g.state.players[0].invalidate_listen();
            cases.push(("choose_active_tune_kill_3ply", g, 3));
        }

        // 7. Reverse-order unequippable weapon fodder (`311503` before `311403`) to verify monotone
        //    fodder dedup + POR has zero false negatives regardless of hand ordering.
        {
            let mut g = GameV2::new_game(
                reg,
                [1301, 1101, 1201],
                &deck,
                [1401, 1501, 1601],
                &deck,
                GameConfigV2::default(),
                106,
            )
            .unwrap();
            g.state.phase = PhaseKind::Action;
            g.state.waiting = WaitingV2::Action { who: 0 };
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
            g.state.players[1].characters[0].hp = 3;
            g.state.players[1].characters[1].alive = false;
            g.state.players[1].characters[1].hp = 0;
            g.state.players[1].characters[2].alive = false;
            g.state.players[1].characters[2].hp = 0;
            g.state.players[0].dice = DicePoolV2::EMPTY;
            g.state.players[0].dice.add(DiceKind::Pyro, 1);
            g.state.players[0].dice.add(DiceKind::Hydro, 2);
            g.state.players[0].hands.clear();
            for oid in [311503u32, 311403] {
                let c = make_hand_card(reg, &mut g, oid);
                g.state.players[0].hands.push(c);
            }
            g.state.players[0].invalidate_listen();
            cases.push(("reverse_order_fodder_2tune_lethal", g, 3));
        }

        for (name, g, max_d) in cases {
            let bits = g.legal_action_bits(reg);
            let ref_res = exhaustive_ref_lethal_dfs(reg, &g, 0, max_d);
            let por_res =
                iterative_deepening_lethal_dfs_bounded(reg, &g, 0, bits, None, max_d, 1024, 500);
            assert_eq!(
                por_res.is_some(),
                ref_res.is_some(),
                "case `{name}`: POR+CDCL ({por_res:?}) disagreed with exhaustive reference ({ref_res:?})"
            );
            if let Some(a) = por_res {
                assert_ne!(
                    (bits >> a) & 1,
                    0,
                    "case `{name}` returned illegal action {a}"
                );
            }
        }
    }

    #[test]
    fn lethal_dfs_finds_7_and_8_ply_lethals_that_depth6_misses() {
        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];

        // Construct an exact 8-ply lethal line:
        // Active Ganyu (slot 0), standby Diluc (slot 1, 3/3 Energy, Dawn costs 4 Pyro = 8 DMG).
        // Opponent has 1 alive char at 10 HP (so Dawn alone = 8 DMG is NOT lethal; must also
        // play Adeptus' Temptation (+3 Burst DMG = 11 DMG)!).
        // Hand: Leave it to Me! (332005, 0 dice), Adeptus' Temptation (333002, 2 dice),
        //       plus 4 distinct non-playable/tunable cards (4 tunes needed to build 4 Pyro dice!).
        // Starting dice: 7 non-Pyro dice (3 Hydro, 2 Electro, 2 Geo) -> 0 Pyro!
        // Exact 8-ply line:
        //   1. Leave it to Me! (0 dice -> next Switch is fast)
        //   2. Switch to Diluc (1 die -> 6 non-Pyro left)
        //   3..6. Tune 4 cards (4 non-Pyro -> 4 Pyro; 2 non-Pyro remain)
        //   7. Adeptus' Temptation on Diluc (2 non-Pyro -> +3 Burst DMG)
        //   8. Diluc Burst Dawn (4 Pyro -> 11 DMG kills 10 HP opp!)
        let mut g8 = GameV2::new_game(
            reg,
            [1101, 1301, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            2026,
        )
        .unwrap();
        g8.state.phase = PhaseKind::Action;
        g8.state.waiting = WaitingV2::Action { who: 0 };
        g8.state.players[0].active_char_uid = g8.state.players[0].characters[0].uid;
        g8.state.players[0].characters[1].energy = 3; // Diluc full energy for Dawn (4 Pyro, 8 DMG)
        g8.state.players[1].active_char_uid = g8.state.players[1].characters[0].uid;
        g8.state.players[1].characters[0].hp = 10;
        g8.state.players[1].characters[1].alive = false;
        g8.state.players[1].characters[1].hp = 0;
        g8.state.players[1].characters[2].alive = false;
        g8.state.players[1].characters[2].hp = 0;
        g8.state.players[0].dice = DicePoolV2::EMPTY;
        g8.state.players[0].dice.add(DiceKind::Hydro, 3);
        g8.state.players[0].dice.add(DiceKind::Electro, 2);
        g8.state.players[0].dice.add(DiceKind::Geo, 2);
        g8.state.players[0].hands.clear();
        // 2x2 realistic deck copies of unequippable Polearm/Sword weapons +
        // Leave it to Me! (332006) + Adeptus' Temptation (333002).
        for oid in [332006u32, 333002, 311403, 311403, 311503, 311503] {
            let c = make_hand_card(reg, &mut g8, oid);
            g8.state.players[0].hands.push(c);
        }
        g8.state.players[0].invalidate_listen();
        let bits8 = g8.legal_action_bits(reg);

        // Legacy depth=6 MUST miss this 8-ply lethal!
        assert_eq!(
            iterative_deepening_lethal_dfs_bounded(reg, &g8, 0, bits8, None, 6, 512, 100),
            None,
            "legacy depth=6 must NOT find an exact 8-ply lethal"
        );

        // 7-ply variant with ALL 4 DISTINCT unequippable cards (opp HP = 8, no Adeptus' Temptation):
        //   Leave it to Me! (332006) + Switch + 4 Tunes + Dawn = 7 plies!
        let mut g7 = g8;
        g7.state.players[1].characters[0].hp = 8;
        g7.state.players[0].dice = DicePoolV2::EMPTY;
        g7.state.players[0].dice.add(DiceKind::Hydro, 2);
        g7.state.players[0].dice.add(DiceKind::Electro, 2);
        g7.state.players[0].dice.add(DiceKind::Geo, 1);
        g7.state.players[0].hands.clear();
        for oid in [332006u32, 311402, 311403, 311502, 311503] {
            let c = make_hand_card(reg, &mut g7, oid);
            g7.state.players[0].hands.push(c);
        }
        g7.state.players[0].invalidate_listen();
        let bits7 = g7.legal_action_bits(reg);
        assert_eq!(
            iterative_deepening_lethal_dfs_bounded(reg, &g7, 0, bits7, None, 6, 512, 100),
            None,
            "legacy depth=6 must NOT find an exact 7-ply lethal"
        );

        let t0 = Instant::now();
        let kill7 = if cfg!(debug_assertions) {
            // Unoptimized debug CI runners can exceed 10ms wall-clock even with identical depth/nodes.
            iterative_deepening_lethal_dfs_bounded(
                reg,
                &g7,
                0,
                bits7,
                None,
                LETHAL_DFS_MAX_DEPTH,
                LETHAL_DFS_MAX_NODES,
                250,
            )
        } else {
            iterative_deepening_lethal_dfs(reg, &g7, 0, bits7, None)
        };
        let dt7 = t0.elapsed();
        assert!(
            kill7.is_some(),
            "A5 POR+CDCL lethal DFS must find the 7-ply lethal (elapsed={dt7:?})"
        );

        let t1 = Instant::now();
        let kill8 = if cfg!(debug_assertions) {
            iterative_deepening_lethal_dfs_bounded(
                reg,
                &g8,
                0,
                bits8,
                None,
                LETHAL_DFS_MAX_DEPTH,
                LETHAL_DFS_MAX_NODES,
                250,
            )
        } else {
            iterative_deepening_lethal_dfs(reg, &g8, 0, bits8, None)
        };
        let dt8 = t1.elapsed();
        assert!(
            kill8.is_some(),
            "A5 POR+CDCL lethal DFS must find the 8-ply lethal (elapsed={dt8:?})"
        );
        let line = find_forced_lethal_line(
            reg,
            &g8,
            0,
            9,
            1024,
            if cfg!(debug_assertions) { 250 } else { 50 },
        );
        assert!(
            matches!(line, Some((d, ref pv)) if (1..=9).contains(&d) && !pv.is_empty()),
            "find_forced_lethal_line must return (depth, non-empty pv) on 8-ply lethal: {line:?}"
        );
        let g_start = GameV2::new_game(
            reg,
            [1101, 1301, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        assert!(find_forced_lethal_line(reg, &g_start, 0, 9, 1024, 20).is_none());
        // Verify strict <= 10 ms wall-clock budget in release builds (debug builds are ~10x slower).
        if !cfg!(debug_assertions) {
            assert!(
                dt7 <= Duration::from_millis(LETHAL_DFS_TIME_CAP_MS),
                "7-ply lethal exceeded 10ms cap: {dt7:?}"
            );
            assert!(
                dt8 <= Duration::from_millis(LETHAL_DFS_TIME_CAP_MS),
                "8-ply lethal exceeded 10ms cap: {dt8:?}"
            );
        }
    }

    #[test]
    fn mg_round_cutoff_treats_next_round_as_leaf_without_expanding() {
        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            77,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.round = 1;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].declared_end = true; // DeclareEnd by P0 ends Round 1 -> Round 2!
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 4);

        let root_bits = game.legal_action_bits(reg);
        let lp = [0.0f32; ACTION_SPACE_SIZE];

        // Baseline (`mg_round_cutoff = false`): creates a Round-2 child node in SoTree.
        let mut tree_off = SoTree::new(0, 16);
        tree_off.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei_off = tree_off
            .find_root_edge(IDX_DECLARE_END)
            .expect("DeclareEnd edge");
        let mut g_off = game;
        let mut path = Vec::new();
        let mut stats = SearchStats::default();
        let (ln_off, _, term_off) = tree_off
            .descend_from_root_edge_inner(
                reg,
                &mut g_off,
                root_ei_off,
                0,
                1.5,
                &mut path,
                true,
                false,
                false,
                1,
                false,
                0.0,
                &mut stats,
            )
            .expect("baseline descent");
        assert!(term_off.is_none());
        assert!(
            g_off.state.round > 1,
            "DeclareEnd when opp declared_end must advance to round 2"
        );
        assert!(
            ln_off.is_some(),
            "mg_round_cutoff=false must create a child node for Round 2"
        );
        assert_eq!(tree_off.nodes.len(), 2);

        // Enabled (`mg_round_cutoff = true`): stops immediately as a round-boundary leaf (`None`)!
        let mut tree_on = SoTree::new(0, 16);
        tree_on.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei_on = tree_on
            .find_root_edge(IDX_DECLARE_END)
            .expect("DeclareEnd edge");
        let mut g_on = game;
        let (ln_on, _, term_on) = tree_on
            .descend_from_root_edge_inner(
                reg, &mut g_on, root_ei_on, 0, 1.5, &mut path, true, false, false, 1, true, 0.0,
                &mut stats,
            )
            .expect("mg_round_cutoff descent");
        assert!(term_on.is_none());
        assert!(g_on.state.round > 1);
        assert!(
            ln_on.is_none(),
            "mg_round_cutoff=true must return leaf_node=None on round crossing"
        );
        assert_eq!(
            tree_on.nodes.len(),
            1,
            "mg_round_cutoff=true must NOT allocate a Round-2 SoNode"
        );
    }

    #[test]
    fn mg_round_cutoff_does_not_truncate_round_zero_init_actives() {
        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            78,
        )
        .unwrap();
        let _ = game.step_rl(reg, Action::SwitchHands(0)); // player 0 keep hand
        let _ = game.step_rl(reg, Action::SwitchHands(0)); // player 1 keep hand -> InitActives
        let _ = game.step_rl(reg, Action::ChooseActive(0)); // player 0 chooses char 0
        assert_eq!(game.state.phase, PhaseKind::InitActives);
        assert_eq!(game.state.round, 0);
        assert_eq!(
            game.state.waiting,
            WaitingV2::ChooseActive {
                who: 1,
                is_init: true,
            }
        );

        let root_bits = game.legal_action_bits(reg);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        let mut tree = SoTree::new(1, 16);
        tree.expand_node(0, 1, reg, &game.state, &lp, root_bits, 0.0);
        let root_ei = tree.find_root_edge(0).expect("ChooseActive(0) edge");
        let mut g = game;
        let mut path = Vec::new();
        let mut stats = SearchStats::default();
        let (leaf_node, _, term) = tree
            .descend_from_root_edge_inner(
                reg, &mut g, root_ei, 1, 1.5, &mut path, true, false, false, 0, true, 0.0,
                &mut stats,
            )
            .expect("R0 InitActives descent");
        assert!(term.is_none());
        assert!(
            g.state.round >= 1,
            "InitActives switch should advance round 0 -> 1"
        );
        assert!(
            leaf_node.is_some(),
            "mg_round_cutoff=true must NOT truncate root_round=0 at 1-ply"
        );
        assert_eq!(tree.nodes.len(), 2);
    }

    #[test]
    fn pub_infoset_hash_has_zero_hidden_info_leak() {
        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut g = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.round = 2;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[1].dice = DicePoolV2::EMPTY;
        g.state.players[1].dice.add(DiceKind::Cryo, 4);
        g.state.players[1].dice.add(DiceKind::Hydro, 2);

        let h_base = pub_infoset_hash(reg, &g.state, 0);

        // Mutate ALL hidden opponent info + observer own draw pile order: hash MUST stay identical!
        let mut g_mut = g;
        let alt_card = reg.find_entity(332005).unwrap();
        let alt_card2 = reg.find_entity(333008).unwrap();
        for hc in g_mut.state.players[1].hands.as_mut_slice() {
            hc.def_idx = alt_card;
            hc.is_revealed = false;
            hc.not_initial = true;
            hc.vars = [9, 8, 7, 6];
        }
        for pc in g_mut.state.players[1].pile.as_mut_slice() {
            pc.def_idx = alt_card2;
        }
        g_mut.state.players[1].initial_pile_defs.clear();
        // Change opponent hidden dice faces while preserving `total() == 6`:
        g_mut.state.players[1].dice = DicePoolV2::EMPTY;
        g_mut.state.players[1].dice.add(DiceKind::Pyro, 5);
        g_mut.state.players[1].dice.add(DiceKind::OmniOrAligned, 1);
        // Mutate opponent `non_initial_played` (hidden):
        g_mut.state.extensions.non_initial_played[1].push(alt_card);
        // Reverse observer's own hidden draw pile:
        g_mut.state.players[0].pile.as_mut_slice().reverse();

        let h_mut = pub_infoset_hash(reg, &g_mut.state, 0);
        assert_eq!(
            h_base, h_mut,
            "pub_infoset_hash leaked hidden opponent cards/dice/pile or own pile order!"
        );

        // Mutating a PUBLIC field (opp dice total or opp HP) MUST change the hash!
        let mut g_pub = g;
        g_pub.state.players[1].dice.add(DiceKind::Pyro, 1);
        assert_ne!(
            h_base,
            pub_infoset_hash(reg, &g_pub.state, 0),
            "pub_infoset_hash must reflect public opponent dice total"
        );
    }

    #[test]
    fn na_st_mpc_progressive_hedging_gates_and_pulls_toward_consensus() {
        let mut tree = SoTree::new(0, 16);
        let k_a = SemanticMoveKey::pack(1, 10, 0, 0);
        let k_b = SemanticMoveKey::pack(1, 11, 1, 0);
        let legal_reps = [(k_a, 3u8), (k_b, 4u8)];
        let ih = 0x1234_5678_9abc_def0u64;

        // Create 5 particle-partitioned observer nodes (`pid = 0..5`) sharing public infoset `ih`.
        // Particles 0..3 strongly prefer `k_a` (visits = [10, 0]); particle 4 prefers `k_b` (visits = [0, 10]).
        let mut node_ids = [0usize; 5];
        for (pid, slot) in node_ids.iter_mut().enumerate() {
            let e0 = tree.edges.len() as i32;
            let (va, vb) = if pid < 4 {
                (10u32, 0u32)
            } else {
                (0u32, 10u32)
            };
            tree.edges.push(SoEdge {
                key: k_a,
                action_idx: 3,
                prior: 0.5,
                prior_count: 1,
                visits: if pid < 3 { va } else { 2 }, // Start with only 3 qualifying particles!
                in_flight: 0,
                avail_count: 10,
                value_sum: 0.0,
                first_child: -1,
                next_edge: -1,
            });
            let e1 = tree.edges.len() as i32;
            tree.edges.push(SoEdge {
                key: k_b,
                action_idx: 4,
                prior: 0.5,
                prior_count: 1,
                visits: if pid < 4 { vb } else { 10 },
                in_flight: 0,
                avail_count: 10,
                value_sum: 0.0,
                first_child: -1,
                next_edge: e0,
            });
            let ni = tree.nodes.len();
            tree.nodes.push(SoNode {
                actor: 0,
                particle_id: pid as u8,
                expanded: true,
                in_flight_expand: false,
                eval_value: 0.0,
                first_edge: e1,
                pub_infoset_hash: 0,
            });
            tree.register_observer_infoset(ni, ih);
            *slot = ni;
        }

        // Only 3 particles (0, 1, 2) have >= 3 visits when pid 3 has 2 and pid 4 has (0, 2) -> must gate OFF!
        let p4_e1 = tree.nodes[node_ids[4]].first_edge as usize;
        let p4_e0 = tree.edges[p4_e1].next_edge as usize;
        tree.edges[p4_e0].visits = 0;
        tree.edges[p4_e1].visits = 2;
        let mut deltas = [0.0f32; ACTION_SPACE_SIZE];
        assert!(
            !tree.compute_na_st_mpc_deltas(node_ids[4], &legal_reps, 0.5, &mut deltas),
            "NA-ST-MPC must gate OFF when fewer than 4 particles have visits >= 3"
        );

        // Now bump pid 3 to 10 visits and pid 4 to 10 visits -> 5 qualifying particles!
        let p3_e0 = tree.edges[tree.nodes[node_ids[3]].first_edge as usize].next_edge as usize;
        tree.edges[p3_e0].visits = 10;
        tree.edges[p4_e1].visits = 10;

        assert!(
            tree.compute_na_st_mpc_deltas(node_ids[4], &legal_reps, 0.5, &mut deltas),
            "NA-ST-MPC must activate when >= 4 particles have visits >= 3"
        );
        // Particle 4 over-visited `k_b` and under-visited `k_a` relative to consensus:
        // must get positive bonus for `k_a` and equal negative penalty for `k_b`!
        assert!(
            deltas[0] > 0.2,
            "expected positive consensus pull on k_a, got {}",
            deltas[0]
        );
        assert!(
            deltas[1] < -0.2,
            "expected negative divergence penalty on k_b, got {}",
            deltas[1]
        );
        assert!(
            (deltas[0] + deltas[1]).abs() < 1e-5,
            "NA-ST-MPC deltas must sum to 0 on simplex: {} + {}",
            deltas[0],
            deltas[1]
        );
    }

    #[test]
    fn quantal_eps_pool_bounds_ev_loss_and_is_deterministic() {
        // Disabled (`eps == 0.0`) is a strict no-op.
        let finalists = [
            (3usize, 0.50f32, 32u32),
            (4usize, 0.48f32, 32u32),
            (67usize, 0.10f32, 16u32),
        ];
        assert_eq!(
            select_quantal_eps_pool_action(&finalists, 0.0, 42, 999),
            None
        );

        // Single visited finalist returns None.
        let one_vis = [(3usize, 0.50f32, 32u32), (4usize, 0.48f32, 0u32)];
        assert_eq!(
            select_quantal_eps_pool_action(&one_vis, 0.05, 42, 999),
            None
        );

        // Tight eps (0.01) excludes action 4 (gap = 0.02 > 0.01) -> only 1 eligible -> None.
        assert_eq!(
            select_quantal_eps_pool_action(&finalists, 0.01, 42, 999),
            None
        );

        // With eps = 0.05: actions 3 (0.50) and 4 (0.48) qualify; action 67 (0.10) is NEVER sampled!
        let mut c3 = 0usize;
        let mut c4 = 0usize;
        for s in 1u32..=2000 {
            let pick = select_quantal_eps_pool_action(&finalists, 0.05, s, 0xdead_beef)
                .expect("2 finalists within eps");
            // Determinism check for same `(seed, state_hash)`:
            assert_eq!(
                Some(pick),
                select_quantal_eps_pool_action(&finalists, 0.05, s, 0xdead_beef)
            );
            assert_ne!(
                pick.0, 67,
                "out-of-band low-EV action must NEVER be sampled"
            );
            if pick.0 == 3 {
                c3 += 1;
            } else if pick.0 == 4 {
                c4 += 1;
            }
        }
        // Theoretical weight ratio: w3 / w4 = 1 / exp(-0.02 / 0.025) = exp(0.8) ≈ 2.2255 -> p3 ≈ 69.0%.
        let p3 = (c3 as f64) / ((c3 + c4) as f64);
        assert!(
            (0.64..=0.74).contains(&p3),
            "expected quantal frequency p3 ≈ 0.690, got {p3:.3} (c3={c3}, c4={c4})"
        );
    }

    #[test]
    fn default_belief_search_config_disables_all_a3_knobs_and_is_deterministic() {
        struct FlatEval;
        impl SearchEvaluator for FlatEval {
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[i] = if mask[i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                out[ACTION_SPACE_SIZE] = 0.05;
                out
            }

            fn eval_leaves(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
                for b in 0..bsz {
                    let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                    for i in 0..ACTION_SPACE_SIZE {
                        row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                            -1.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    row[ACTION_SPACE_SIZE] = 0.05;
                }
                out
            }

            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_vec: &[f32],
                _mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
            }
        }

        let cfg = BeliefSearchConfig::default();
        assert!(!cfg.mg_round_cutoff);
        assert_eq!(cfg.na_st_mpc_rho, 0.0);
        assert_eq!(cfg.quantal_eps_pool, 0.0);
        assert_eq!(cfg.mps_prior_weight, 0.0);
        assert!(cfg.mps_prior_path.is_none());

        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.round = 1;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 6);

        let base_cfg = BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 4,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let d1 = belief_puct_search_blind_detailed_with_eval(
            reg,
            &game,
            &FlatEval,
            base_cfg.clone(),
            123,
            None,
            None,
            None,
        );
        let d2 = belief_puct_search_blind_detailed_with_eval(
            reg,
            &game,
            &FlatEval,
            base_cfg.clone(),
            123,
            None,
            None,
            None,
        );
        assert_eq!(d1.action_idx, d2.action_idx);
        assert_eq!(d1.best_q.to_bits(), d2.best_q.to_bits());
        assert_eq!(d1.sims_used, d2.sims_used);
        assert_eq!(d1.unique_evals, d2.unique_evals);

        // End-to-end smoke with all three A3 knobs enabled simultaneously.
        let a3_cfg = BeliefSearchConfig {
            mg_round_cutoff: true,
            na_st_mpc_rho: 0.25,
            quantal_eps_pool: 0.05,
            ..base_cfg
        };
        let d_a3 = belief_puct_search_blind_detailed_with_eval(
            reg, &game, &FlatEval, a3_cfg, 123, None, None, None,
        );
        let bits = game.legal_action_bits(reg);
        assert_ne!((bits >> d_a3.action_idx) & 1, 0);
        assert!(d_a3.sims_used > 0);
    }

    #[test]
    fn def_guard_ignores_unpinned_belief_dice() {
        let reg = &retaim_core::REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1301, 1201, 1101],
            &deck,
            retaim_core::v2::state::GameConfigV2::default(),
            42,
        )
        .unwrap();
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.round = 2;
        // Observer's active char is at 2 HP (lethal range if opponent had 3 Pyro/Omni dice).
        game.state.players[0].characters[0].hp = 2;
        game.state.players[0].characters[1].alive = false;
        game.state.players[0].characters[1].hp = 0;
        game.state.players[0].characters[2].alive = false;
        game.state.players[0].characters[2].hp = 0;
        // Give opponent 8 dice total, but 0 pinned in `min_known_dice`, while `root_belief`
        // strongly suggests 100% Omni dice. Fixed def_guard must NOT hallucinate opp lethal.
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);
        let mut belief = [0.0f32; PRIVILEGED_DIM];
        belief[7] = 1.0;
        let ev_unpinned = OppDeckEvidence {
            min_known_dice: [0u8; 8],
            ..OppDeckEvidence::default()
        };
        let cands = [(IDX_DECLARE_END, 0usize)];
        let (verdicts_unpinned, _, _) = find_defensive_opp_lethal_candidates_tracked(
            reg,
            &game,
            0,
            &belief,
            &cands,
            None,
            Some(&ev_unpinned),
        );
        assert_ne!(
            verdicts_unpinned[0],
            DefGuardVerdict::OppLethal,
            "unpinned belief dice must NOT trigger hard def_guard OppLethal veto"
        );
    }

    #[test]
    fn advance_interior_reroll_steps_to_action_phase() {
        let reg = &retaim_core::REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            retaim_core::v2::state::GameConfigV2 {
                always_omni: false,
                ..retaim_core::v2::state::GameConfigV2::default()
            },
            99,
        )
        .unwrap();
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::ChooseActive(0));
        game.step_rl(reg, Action::ChooseActive(0));
        assert!(matches!(game.state.waiting, WaitingV2::RerollDice { .. }));
        let bits = advance_interior_forced_and_reroll(reg, &mut game);
        assert!(
            matches!(game.state.waiting, WaitingV2::Action { .. }),
            "interior reroll resolver must land cleanly on Action phase, got {:?}",
            game.state.waiting
        );
        assert!(bits != 0);
    }

    #[test]
    fn pick_interior_reroll_keeps_active_elem_and_pairs() {
        let reg = &retaim_core::REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            retaim_core::v2::state::GameConfigV2 {
                always_omni: false,
                ..retaim_core::v2::state::GameConfigV2::default()
            },
            99,
        )
        .unwrap();
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::ChooseActive(0));
        game.step_rl(reg, Action::ChooseActive(0));
        let who = match game.state.waiting {
            WaitingV2::RerollDice { who, .. } => who,
            other => panic!("expected RerollDice, got {other:?}"),
        };
        let active_elem = {
            let p = &game.state.players[who as usize];
            let ac = p
                .characters
                .iter()
                .find(|c| c.uid == p.active_char_uid && c.alive)
                .unwrap();
            tag_bit::element_from_tags(reg.characters[ac.def_idx as usize].tags) as usize
        };
        let pair_elem = ((active_elem % 7) + 1) as u8;
        let mut pool = DicePoolV2::EMPTY;
        pool.add(DiceKind::from_u8(active_elem as u8), 2);
        pool.add(DiceKind::from_u8(pair_elem), 2);
        let mut singles = 0u8;
        for e in 1..=7u8 {
            if usize::from(e) != active_elem && e != pair_elem && singles < 4 {
                pool.add(DiceKind::from_u8(e), 1);
                singles += 1;
            }
        }
        game.state.players[who as usize].dice = pool;
        let bits = game.legal_action_bits(reg);
        let ra = pick_interior_reroll_action(reg, &game, bits).expect("reroll action");
        let preset = (ra - IDX_REROLL_BASE) as u8;
        let keep_mask = reroll_preset_to_keep_mask_v2(reg, &game.state, who, preset);
        assert_ne!(
            keep_mask & (1u8 << (active_elem - 1)),
            0,
            "interior reroll must KEEP active element {active_elem}, got keep_mask={keep_mask:#b}"
        );
        assert_ne!(
            keep_mask & (1u8 << (pair_elem - 1)),
            0,
            "interior reroll must KEEP off-element pair {pair_elem}, got keep_mask={keep_mask:#b}"
        );
    }

    #[test]
    fn unique_evals_reports_per_rpc_not_cumulative_cache_len() {
        struct DummyEval;
        impl SearchEvaluator for DummyEval {
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[i] = if mask[i] > 0.5 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                out[ACTION_SPACE_SIZE] = 0.1;
                out
            }
            fn eval_leaves(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let stride = ACTION_SPACE_SIZE + 1;
                let mut out = vec![0.0f32; bsz * stride];
                for b in 0..bsz {
                    let row_m = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                    for i in 0..ACTION_SPACE_SIZE {
                        out[b * stride + i] = if row_m[i] > 0.5 {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    out[b * stride + ACTION_SPACE_SIZE] = 0.1;
                }
                out
            }
            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_v: &[f32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let stride = ACTION_SPACE_SIZE + 2;
                let mut out = vec![0.0f32; bsz * stride];
                for b in 0..bsz {
                    let row_m = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                    for i in 0..ACTION_SPACE_SIZE {
                        out[b * stride + i] = if row_m[i] > 0.5 {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    out[b * stride + ACTION_SPACE_SIZE] = 0.1;
                    out[b * stride + ACTION_SPACE_SIZE + 1] = 0.1;
                }
                out
            }
        }
        let reg = &retaim_core::REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            retaim_core::v2::state::GameConfigV2::default(),
            42,
        )
        .unwrap();
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::ChooseActive(0));
        game.step_rl(reg, Action::ChooseActive(0));
        let mut cache = MatchEvalCache::with_capacity(128);
        let cfg = BeliefSearchConfig {
            num_worlds: 2,
            sims_per_world: 4,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let d1 = belief_puct_search_detailed_masked_with_evidence_eval_cache(
            reg,
            &game,
            &DummyEval,
            cfg.clone(),
            1,
            None,
            None,
            None,
            Some(&mut cache),
        );
        let cache_len_after_1 = cache.len();
        assert!(cache_len_after_1 >= 2);
        assert_eq!(d1.unique_evals, cache_len_after_1);

        let d2 = belief_puct_search_detailed_masked_with_evidence_eval_cache(
            reg,
            &game,
            &DummyEval,
            cfg,
            1,
            None,
            None,
            None,
            Some(&mut cache),
        );
        assert_eq!(
            d2.unique_evals,
            1,
            "second identical RPC hitting MatchEvalCache must report only root eval (1), not cumulative cache len ({})",
            cache.len()
        );
    }

    #[test]
    fn blind_exit_target_simplex_symmetry_stochastic_and_zero_leak() {
        struct BiasEval;
        impl SearchEvaluator for BiasEval {
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                let mut cnt = 0usize;
                for (i, &m) in mask.iter().enumerate() {
                    if m > 0.5 {
                        out[i] = -((i % 5) as f32) * 0.25;
                        cnt += 1;
                    } else {
                        out[i] = -1e9;
                    }
                }
                let max_l = out[..ACTION_SPACE_SIZE]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum_e: f32 = mask
                    .iter()
                    .enumerate()
                    .filter(|&(_, &m)| m > 0.5)
                    .map(|(i, _)| (out[i] - max_l).exp())
                    .sum();
                let lse = max_l + sum_e.max(1e-9).ln();
                if cnt > 0 {
                    for (i, &m) in mask.iter().enumerate() {
                        out[i] = if m > 0.5 { out[i] - lse } else { -1e9 };
                    }
                }
                out[ACTION_SPACE_SIZE] = 0.15;
                out
            }

            fn eval_leaves(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
                for r in 0..bsz {
                    let mrow = &mask[r * ACTION_SPACE_SIZE..(r + 1) * ACTION_SPACE_SIZE];
                    let orow = &mut out[r * LEAVES_STRIDE..(r + 1) * LEAVES_STRIDE];
                    let n_leg = mrow.iter().filter(|&&m| m > 0.5).count().max(1);
                    let lp = -(n_leg as f32).ln();
                    for (i, &m) in mrow.iter().enumerate() {
                        orow[i] = if m > 0.5 { lp } else { -1e9 };
                    }
                    orow[ACTION_SPACE_SIZE] = ((r as f32) * 0.07).sin() * 0.4;
                }
                out
            }

            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_v: &[f32],
                _mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
            }
        }

        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            77,
        )
        .unwrap();
        let cfg = BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 4,
            max_considered_actions: 6,
            disable_def_guard: true,
            max_lethal_depth: 5,
            ..BeliefSearchConfig::default()
        };

        // 1. Stochastic mulligan root must set policy_valid = false and sum to 1.0 over legal bits.
        let mull_t = belief_puct_search_blind_exit_with_eval_cache(
            reg,
            &game,
            &BiasEval,
            cfg.clone(),
            11,
            1.25,
            None,
        );
        assert!(!mull_t.policy_valid);
        let mull_sum: f32 = mull_t.pi_exit.iter().sum();
        assert!((mull_sum - 1.0).abs() < 1e-4, "mull sum={mull_sum}");

        // Advance to an Action phase decision.
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::SwitchHands(0));
        game.step_rl(reg, Action::ChooseActive(0));
        game.step_rl(reg, Action::ChooseActive(0));
        let mut guard = 0;
        while matches!(game.state.waiting, WaitingV2::RerollDice { .. }) && guard < 8 {
            let bits_r = game.legal_action_bits(reg);
            let a_r = bits_r.trailing_zeros() as usize;
            if let Some(act) = Action::from_index(a_r, game.state.waiting.is_choose_active()) {
                game.step_rl(reg, act);
            }
            guard += 1;
        }
        let obs_actor = game.state.current_actor().unwrap();
        let opp = ((obs_actor & 1) ^ 1) as usize;
        let bits = game.legal_action_bits(reg);

        let t1 = belief_puct_search_blind_exit_with_eval_cache(
            reg,
            &game,
            &BiasEval,
            cfg.clone(),
            123,
            1.25,
            None,
        );
        assert!(t1.policy_valid);
        assert!((-1.0..=1.0).contains(&t1.v_mix));
        let sum_pi: f32 = t1.pi_exit.iter().sum();
        assert!((sum_pi - 1.0).abs() < 1e-4, "pi_exit sum={sum_pi}");
        for (a, &p) in t1.pi_exit.iter().enumerate() {
            if ((bits >> a) & 1) == 0 {
                assert_eq!(p, 0.0, "illegal action {a} got nonzero prob");
            }
        }

        // 2. Zero-leak invariance: mutate opponent hidden hand & pile cards completely.
        let mut g_pert = game;
        let alt_oid = 332020u32;
        if let Some(alt_def) = reg.find_entity(alt_oid) {
            let p_opp = &mut g_pert.state.players[opp];
            for hi in p_opp.hands.as_mut_slice() {
                hi.def_idx = alt_def;
            }
            for pi in p_opp.pile.as_mut_slice() {
                pi.def_idx = alt_def;
            }
            for ip in p_opp.initial_pile_defs.as_mut_slice() {
                *ip = alt_def;
            }
        }
        let t2 = belief_puct_search_blind_exit_with_eval_cache(
            reg, &g_pert, &BiasEval, cfg, 123, 1.25, None,
        );
        assert_eq!(t1.decision.action_idx, t2.decision.action_idx);
        assert_eq!(t1.v_mix.to_bits(), t2.v_mix.to_bits());
        for a in 0..ACTION_SPACE_SIZE {
            assert_eq!(t1.pi_exit[a].to_bits(), t2.pi_exit[a].to_bits());
        }
    }

    #[test]
    fn large_gpu_wave_does_not_starve_budget_on_skipped_inflight() {
        struct LargeWaveEval;
        impl SearchEvaluator for LargeWaveEval {
            fn prefers_large_gpu_waves(&self) -> bool {
                true
            }
            fn eval_root_with_belief(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[i] = if mask[i] > 0.5 { 0.0 } else { -1e9 };
                }
                out[ACTION_SPACE_SIZE] = 0.05;
                out
            }
            fn eval_leaves(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
                for b in 0..bsz {
                    for i in 0..ACTION_SPACE_SIZE {
                        let m = mask[b * ACTION_SPACE_SIZE + i];
                        out[b * LEAVES_STRIDE + i] = if m > 0.5 { 0.0 } else { -1e9 };
                    }
                    out[b * LEAVES_STRIDE + ACTION_SPACE_SIZE] = 0.0;
                }
                out
            }
            fn eval_leaves_with_oracle(
                &self,
                _obs: &[f32],
                _tok: &[i32],
                _eq: &[i32],
                _priv_v: &[f32],
                mask: &[f32],
                bsz: usize,
            ) -> Vec<f32> {
                let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
                for b in 0..bsz {
                    for i in 0..ACTION_SPACE_SIZE {
                        let m = mask[b * ACTION_SPACE_SIZE + i];
                        out[b * LEAVES_ORACLE_STRIDE + i] = if m > 0.5 { 0.0 } else { -1e9 };
                    }
                }
                out
            }
        }

        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1301, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            2026,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        game.state.players[0].invalidate_listen();

        let cfg = BeliefSearchConfig {
            num_worlds: 8,
            sims_per_world: 16,
            max_considered_actions: 4,
            c_puct: 1.5,
            deadline_ms: None,
            adaptive_budget: false,
            blind_opp_deck: true,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_blind_detailed_with_eval(
            reg,
            &game,
            &LargeWaveEval,
            cfg,
            77,
            None,
            None,
            None,
        );
        assert!(dec.root_v_pub.is_finite());
        assert!(
            dec.sims_used >= 120,
            "skipped_inflight must not starve nominal 128-sim budget: sims_used={} skipped={} stop={}",
            dec.sims_used,
            dec.stats.skipped_inflight,
            dec.stats.stop_reason
        );
    }
}
