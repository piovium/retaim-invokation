// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v3.5 Gumbel Sequential Halving (`g = 0` at test time) + Belief-Sampled SO-ISMCTS:
// - 1-ply immediate lethal pre-check (<5 us, independent of opponent hidden state)
// - Shared Single-Observer ISMCTS tree (nodes keyed by action sequence, availability-weighted PUCT)
// - Root evaluated ONCE via `forward_search_with_belief` -> `(prior, V_pub, belief[64])`
// - Zero-covariate-shift leaf evaluation via decoupled `V_pub(ctx)` (`forward_search`) + FNV-1a cache
// - Belief-sampled opponent dice + top-32 staple threat-weighted determinization (zero hidden-info peeking!)
// - Zero-virtual-loss root waves via Gumbel Sequential Halving (`g = 0` deterministic test-time ranking)
// - Hard `Instant` deadline bounding compatible with live `SSERpc.timer`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use burn::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_actor_f32_mask,
    staple_index_for_def,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::defs::RegistryV2;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::{CardInst, DicePoolV2, GameStateV2, MAX_HANDS, MAX_PILE};
use retaim_core::v2::types::DiceKind;

use crate::model::RetaimNet;

const FPU_REDUCTION: f32 = 0.25;
const GUMBEL_C_VISIT: f32 = 50.0;
const GUMBEL_C_SCALE: f32 = 1.0;
const DEFAULT_MAX_CONSIDERED_ACTIONS: usize = 8;
const MAX_WAVE_LEAVES: usize = 32;

#[derive(Clone, Copy, Debug)]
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
}

impl Default for BeliefSearchConfig {
    fn default() -> Self {
        Self {
            num_worlds: 8,
            sims_per_world: 16,
            c_puct: 1.5,
            max_considered_actions: DEFAULT_MAX_CONSIDERED_ACTIONS,
            deadline_ms: None,
        }
    }
}

#[derive(Clone)]
struct SoEdge {
    action_idx: u8,
    prior: f32,
    visits: u32,
    avail_count: u32,
    value_sum: f32,
    child: i32, // -1 = uncreated
}

#[derive(Clone)]
struct SoNode {
    actor: u8,
    expanded: bool,
    eval_value: f32,
    edge_start: u32,
    edge_len: u16,
}

impl SoNode {
    fn new(actor: u8) -> Self {
        Self {
            actor,
            expanded: false,
            eval_value: 0.0,
            edge_start: 0,
            edge_len: 0,
        }
    }
}

struct SoTree {
    nodes: Vec<SoNode>,
    edges: Vec<SoEdge>,
}

impl SoTree {
    fn new(root_actor: u8, capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(SoNode::new(root_actor));
        Self {
            nodes,
            edges: Vec::with_capacity(capacity * 10),
        }
    }

    fn expand_node(&mut self, node_idx: usize, log_probs_row: &[f32], bits: u128, eval_value: f32) {
        if self.nodes[node_idx].expanded {
            return;
        }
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
        let edge_start = self.edges.len();
        let mut scan = bits;
        while scan != 0 {
            let a = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let lp = log_probs_row[a];
            let p = if lp.is_finite() && max_lp.is_finite() {
                (lp - max_lp).exp()
            } else {
                0.0
            };
            sum += p;
            self.edges.push(SoEdge {
                action_idx: a as u8,
                prior: p,
                visits: 0,
                avail_count: 0,
                value_sum: 0.0,
                child: -1,
            });
        }
        let edge_end = self.edges.len();
        let edge_len = edge_end - edge_start;
        if sum.is_finite() && sum > 0.0 {
            let inv = 1.0 / sum;
            for e in &mut self.edges[edge_start..edge_end] {
                e.prior *= inv;
            }
        } else if edge_len > 0 {
            let uniform = 1.0 / (edge_len as f32);
            for e in &mut self.edges[edge_start..edge_end] {
                e.prior = uniform;
            }
        }
        let node = &mut self.nodes[node_idx];
        node.edge_start = edge_start as u32;
        node.edge_len = edge_len as u16;
        node.eval_value = if eval_value.is_finite() {
            eval_value.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        node.expanded = true;
    }

    /// Find root edge index for `action_idx`.
    fn find_root_edge(&self, action_idx: usize) -> Option<usize> {
        let n = &self.nodes[0];
        let s = n.edge_start as usize;
        let e = s + n.edge_len as usize;
        (s..e).find(|&ei| self.edges[ei].action_idx as usize == action_idx)
    }

    /// Step a determinized world from a chosen root edge down through the shared SO-ISMCTS tree
    /// until reaching an unexpanded node or terminal state.
    /// Returns `(leaf_node_idx, leaf_state, leaf_actor, terminal_val_opt)`.
    fn descend_from_root_edge(
        &mut self,
        reg: &RegistryV2,
        mut det_game: GameV2,
        root_edge_idx: usize,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
    ) -> (usize, GameV2, u8, Option<f32>) {
        path.clear();
        let root_actor = self.nodes[0].actor;
        let root_act_idx = self.edges[root_edge_idx].action_idx as usize;
        self.edges[root_edge_idx].avail_count += 1;
        path.push((0, root_edge_idx));

        if let Some(act) =
            Action::from_index(root_act_idx, det_game.state.waiting.is_choose_active())
        {
            det_game.step_rl(reg, act);
        }
        advance_forced_1_action(reg, &mut det_game);

        if det_game.state.is_terminal() {
            let tv = terminal_val_for(&det_game.state, root_actor);
            return (0, det_game, root_actor, Some(tv));
        }

        let mut cur = if self.edges[root_edge_idx].child >= 0 {
            self.edges[root_edge_idx].child as usize
        } else {
            let new_idx = self.nodes.len();
            self.nodes
                .push(SoNode::new(det_game.state.current_actor().unwrap_or(0)));
            self.edges[root_edge_idx].child = new_idx as i32;
            return (
                new_idx,
                det_game,
                det_game.state.current_actor().unwrap_or(0),
                None,
            );
        };

        // Depth >= 1: SO-ISMCTS availability-weighted PUCT over edges legal in THIS determinization
        for _ in 0..48 {
            let n_expanded = self.nodes[cur].expanded;
            let e_start = self.nodes[cur].edge_start as usize;
            let e_len = self.nodes[cur].edge_len as usize;
            if !n_expanded || e_len == 0 {
                let actor = det_game.state.current_actor().unwrap_or(0);
                self.nodes[cur].actor = actor;
                return (cur, det_game, actor, None);
            }

            let cur_actor = det_game.state.current_actor().unwrap_or(0);
            let cur_bits = det_game.legal_action_bits(reg);
            if cur_bits == 0 {
                return (cur, det_game, cur_actor, Some(0.0));
            }
            let e_end = e_start + e_len;
            let fpu = (self.nodes[cur].eval_value - FPU_REDUCTION).clamp(-1.0, 1.0);

            let mut best_edge: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            let mut legal_avail_total = 0u32;
            for edge in &mut self.edges[e_start..e_end] {
                if ((cur_bits >> edge.action_idx) & 1) != 0 {
                    edge.avail_count += 1;
                    legal_avail_total += edge.visits;
                }
            }
            let sqrt_n = ((legal_avail_total + 1) as f32).sqrt();

            for (rel_ei, edge) in self.edges[e_start..e_end].iter().enumerate() {
                if ((cur_bits >> edge.action_idx) & 1) == 0 {
                    continue;
                }
                let q = if edge.visits > 0 {
                    edge.value_sum / (edge.visits as f32)
                } else {
                    fpu
                };
                let avail_scale = ((edge.avail_count.max(1) as f32).sqrt()).min(sqrt_n);
                let u = c_puct * edge.prior * avail_scale / (1.0 + edge.visits as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_edge = Some(e_start + rel_ei);
                }
            }

            let Some(chosen_edge) = best_edge else {
                return (cur, det_game, cur_actor, None);
            };

            path.push((cur, chosen_edge));
            let act_idx = self.edges[chosen_edge].action_idx as usize;
            if let Some(act) =
                Action::from_index(act_idx, det_game.state.waiting.is_choose_active())
            {
                det_game.step_rl(reg, act);
            }
            advance_forced_1_action(reg, &mut det_game);

            if det_game.state.is_terminal() {
                let tv = terminal_val_for(&det_game.state, cur_actor);
                return (cur, det_game, cur_actor, Some(tv));
            }

            let child_id = self.edges[chosen_edge].child;
            if child_id >= 0 {
                cur = child_id as usize;
            } else {
                let new_idx = self.nodes.len();
                let next_actor = det_game.state.current_actor().unwrap_or(0);
                self.nodes.push(SoNode::new(next_actor));
                self.edges[chosen_edge].child = new_idx as i32;
                return (new_idx, det_game, next_actor, None);
            }
        }

        let actor = det_game.state.current_actor().unwrap_or(0);
        (cur, det_game, actor, None)
    }

    fn backup(&mut self, path: &[(usize, usize)], leaf_actor: u8, leaf_val: f32) {
        let mut val = if leaf_val.is_finite() {
            leaf_val.clamp(-1.5, 1.5)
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

#[inline]
fn advance_forced_1_action(reg: &RegistryV2, game: &mut GameV2) {
    for _ in 0..8 {
        if game.state.is_terminal() {
            break;
        }
        let bits = game.legal_action_bits(reg);
        if bits.count_ones() != 1 {
            break;
        }
        let only = bits.trailing_zeros() as usize;
        if let Some(a) = Action::from_index(only, game.state.waiting.is_choose_active()) {
            game.step_rl(reg, a);
        } else {
            break;
        }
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

/// Belief-sampled opponent dice + top-32 staple threat-weighted determinization (zero hidden-info peeking!).
fn sample_belief_determinization(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_belief: &[f32; PRIVILEGED_DIM],
    rng: &mut MinStdRng,
) -> GameV2 {
    let mut det = *game;
    let opp = ((observer & 1) as usize) ^ 1;

    // 1. Sample opponent dice from Belief Head `[0..8]` + smooth prior floor while conserving total dice count
    let total_dice = det.state.players[opp].dice.total();
    if total_dice > 0 {
        let mut weights = [0.0f32; 8];
        let mut w_sum = 0.0f32;
        for (dst, &raw) in weights.iter_mut().zip(root_belief[..8].iter()) {
            let w = if raw.is_finite() {
                raw.clamp(0.0, 8.0) + 0.05
            } else {
                0.125
            };
            *dst = w;
            w_sum += w;
        }
        let mut new_dice = DicePoolV2::EMPTY;
        for _ in 0..total_dice {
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

    // 2. Threat-weighted opponent hand draw from `opp.hands ∪ opp.pile` using `sigmoid(belief[32..64])`
    let hand_len = det.state.players[opp].hands.len();
    let pile_len = det.state.players[opp].pile.len();
    let total = hand_len + pile_len;
    if hand_len > 0 && pile_len > 0 && total <= MAX_HANDS + MAX_PILE {
        let mut keyed = [(0.0f32, CardInst::default()); MAX_HANDS + MAX_PILE];
        let mut idx = 0usize;
        for &hc in det.state.players[opp].hands.as_slice() {
            let w = staple_index_for_def(reg, hc.def_idx)
                .map_or(1.0, |si| 1.0 + 3.0 * sigmoid(root_belief[32 + si]));
            let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
            keyed[idx] = (-u.ln() / w, hc);
            idx += 1;
        }
        for &pc in det.state.players[opp].pile.as_slice() {
            let w = staple_index_for_def(reg, pc.def_idx)
                .map_or(1.0, |si| 1.0 + 3.0 * sigmoid(root_belief[32 + si]));
            let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
            keyed[idx] = (-u.ln() / w, pc);
            idx += 1;
        }
        keyed[..total].sort_by(|a, b| a.0.total_cmp(&b.0));

        det.state.players[opp].hands.clear();
        for &(_, card) in &keyed[..hand_len] {
            det.state.players[opp].hands.push(card);
        }
        det.state.players[opp].pile.clear();
        for &(_, card) in &keyed[hand_len..total] {
            det.state.players[opp].pile.push(card);
        }
        det.state.players[opp].listen_dirty = true;
    } else {
        det.determinize_for_observer(observer, rng);
    }
    det
}

#[inline]
fn gumbel_sigma(q: f32, max_visits: u32) -> f32 {
    (GUMBEL_C_VISIT + max_visits as f32) * GUMBEL_C_SCALE * q
}

/// Run Gumbel Sequential Halving (`g = 0` at test time) + Belief-Sampled SO-ISMCTS search,
/// returning a strictly legal RL action index `0..ACTION_SPACE_SIZE`.
pub fn belief_puct_search(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
) -> usize {
    let deadline = cfg
        .deadline_ms
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    belief_puct_search_with_deadline(reg, game, net, device, cfg, seed, deadline)
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search
/// (accepts an explicit `Option<Instant>` deadline derived from live `SSERpc.timer`).
pub fn belief_puct_search_with_deadline(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
) -> usize {
    let root_bits = game.legal_action_bits(reg);
    let legal_count = root_bits.count_ones() as usize;
    if legal_count == 0 {
        return 57;
    }
    let first_legal = root_bits.trailing_zeros() as usize;
    if legal_count == 1 {
        return first_legal;
    }

    let observer = game.state.current_actor().unwrap_or(0);
    let is_choose = game.state.waiting.is_choose_active();
    // 1. 1-ply immediate lethal pre-check (<5 us, independent of opponent hidden cards/dice)
    let mut scan = root_bits;
    let mut probe = *game;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if let Some(act) = Action::from_index(idx, is_choose) {
            game.clone_into(&mut probe);
            let out = probe.step_rl(reg, act);
            if out.terminal && out.winner == observer {
                return idx;
            }
        }
    }

    let total_budget = (cfg.num_worlds.max(1) * cfg.sims_per_world.max(1)).max(2);
    let mut rng = MinStdRng::new(seed.max(1));

    let mut tmp_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tmp_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut tmp_eq = [0i32; CHAR_EQUIP_SLOTS];
    let mut tmp_mask = [0.0f32; ACTION_SPACE_SIZE];

    // 2. Single Root Evaluation via `forward_search_with_belief`:
    //    obtains prior logits, zero-covariate-shift `V_pub`, AND opponent belief `[64]` in 1 pass!
    let mut eval_cache: HashMap<u64, ([f32; ACTION_SPACE_SIZE], f32)> =
        HashMap::with_capacity(total_budget + 16);
    let mut root_lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    let mut root_belief = [0.0f32; PRIVILEGED_DIM];
    let root_v_pub: f32;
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
        let obs_t = Tensor::<1>::from_data(tmp_obs.as_slice(), device).reshape([1, ACTOR_OBS_DIM]);
        let tok_t =
            Tensor::<1, Int>::from_data(tmp_tok.as_slice(), device).reshape([1, NUM_ENTITY_TOKENS]);
        let eq_t =
            Tensor::<1, Int>::from_data(tmp_eq.as_slice(), device).reshape([1, CHAR_EQUIP_SLOTS]);
        let msk_t =
            Tensor::<1>::from_data(tmp_mask.as_slice(), device).reshape([1, ACTION_SPACE_SIZE]);
        let (lp_t, val_t, bel_t) = net.forward_search_with_belief(obs_t, tok_t, eq_t, msk_t);
        let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1), bel_t], 1);
        let pvec: Vec<f32> = packed.into_data().try_to_vec().unwrap();
        root_lp.copy_from_slice(&pvec[..ACTION_SPACE_SIZE]);
        root_v_pub = if pvec[ACTION_SPACE_SIZE].is_finite() {
            pvec[ACTION_SPACE_SIZE].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        root_belief
            .copy_from_slice(&pvec[ACTION_SPACE_SIZE + 1..ACTION_SPACE_SIZE + 1 + PRIVILEGED_DIM]);
        eval_cache.insert(r_hash, (root_lp, root_v_pub));
    }

    // Initialize shared SO-ISMCTS tree & expand root
    let mut tree = SoTree::new(observer, total_budget + 8);
    tree.expand_node(0, &root_lp, root_bits, root_v_pub);

    // 3. Gumbel Sequential Halving (`g = 0` at test time -> top-m legal actions by prior logit)
    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(legal_count); // (action_idx, root_edge_idx)
    let mut scan = root_bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if let Some(ei) = tree.find_root_edge(a) {
            candidates.push((a, ei));
        }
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
        l2.total_cmp(&l1)
    });
    let m_init = legal_count.min(cfg.max_considered_actions.max(2));
    candidates.truncate(m_init);

    let num_phases = (candidates.len() as f32).log2().ceil().max(1.0) as usize;
    let sims_per_phase_budget = (total_budget / num_phases).max(candidates.len());

    struct PendingLeaf {
        leaf_node: usize,
        leaf_actor: u8,
        path: Vec<(usize, usize)>,
        bits: u128,
        batch_slot: usize,
    }

    let mut pending: Vec<PendingLeaf> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_hashes: Vec<u64> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_obs = Vec::with_capacity(MAX_WAVE_LEAVES * ACTOR_OBS_DIM);
    let mut batch_tok = Vec::with_capacity(MAX_WAVE_LEAVES * NUM_ENTITY_TOKENS);
    let mut batch_eq = Vec::with_capacity(MAX_WAVE_LEAVES * CHAR_EQUIP_SLOTS);
    let mut batch_mask = Vec::with_capacity(MAX_WAVE_LEAVES * ACTION_SPACE_SIZE);
    let mut path_scratch: Vec<(usize, usize)> = Vec::with_capacity(24);
    let mut sims_used = 0usize;

    // 4. Zero-VL Root Waves across Sequential Halving phases
    for _phase in 0..num_phases {
        if candidates.len() <= 1 || sims_used >= total_budget {
            break;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let m_cur = candidates.len();
        let rem_budget = total_budget.saturating_sub(sims_used);
        let phase_sims = sims_per_phase_budget.min(rem_budget);
        let visits_per_cand = (phase_sims / m_cur).max(1);

        let mut cand_done = 0usize;
        while cand_done < visits_per_cand {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let reps = (MAX_WAVE_LEAVES / m_cur).clamp(1, visits_per_cand - cand_done);
            cand_done += reps;

            pending.clear();
            batch_hashes.clear();
            batch_obs.clear();
            batch_tok.clear();
            batch_eq.clear();
            batch_mask.clear();

            for &(_act_idx, root_ei) in &candidates {
                for _ in 0..reps {
                    sims_used += 1;
                    let det =
                        sample_belief_determinization(reg, game, observer, &root_belief, &mut rng);
                    let (leaf_node, leaf_state, leaf_actor, term_opt) = tree
                        .descend_from_root_edge(reg, det, root_ei, cfg.c_puct, &mut path_scratch);

                    if let Some(tval) = term_opt {
                        tree.backup(&path_scratch, leaf_actor, tval);
                        continue;
                    }
                    if tree.nodes[leaf_node].expanded {
                        let v = tree.nodes[leaf_node].eval_value;
                        tree.backup(&path_scratch, leaf_actor, v);
                        continue;
                    }

                    let bits = encode_actor_f32_mask(
                        reg,
                        &leaf_state,
                        &mut tmp_obs,
                        &mut tmp_tok,
                        &mut tmp_eq,
                        &mut tmp_mask,
                    );
                    let hash = hash_public_obs(&tmp_obs, &tmp_tok, &tmp_eq, bits);
                    if let Some((cached_lp, cached_val)) = eval_cache.get(&hash) {
                        tree.expand_node(leaf_node, cached_lp, bits, *cached_val);
                        tree.backup(&path_scratch, leaf_actor, *cached_val);
                        continue;
                    }
                    let batch_slot =
                        if let Some(existing) = batch_hashes.iter().position(|&eh| eh == hash) {
                            existing
                        } else {
                            let slot = batch_hashes.len();
                            batch_hashes.push(hash);
                            batch_obs.extend_from_slice(&tmp_obs);
                            batch_tok.extend_from_slice(&tmp_tok);
                            batch_eq.extend_from_slice(&tmp_eq);
                            batch_mask.extend_from_slice(&tmp_mask);
                            slot
                        };
                    pending.push(PendingLeaf {
                        leaf_node,
                        leaf_actor,
                        path: path_scratch.clone(),
                        bits,
                        batch_slot,
                    });
                }
            }

            if batch_hashes.is_empty() {
                continue;
            }
            let bsz = batch_hashes.len();
            let obs_t =
                Tensor::<1>::from_data(batch_obs.as_slice(), device).reshape([bsz, ACTOR_OBS_DIM]);
            let tok_t = Tensor::<1, Int>::from_data(batch_tok.as_slice(), device)
                .reshape([bsz, NUM_ENTITY_TOKENS]);
            let eq_t = Tensor::<1, Int>::from_data(batch_eq.as_slice(), device)
                .reshape([bsz, CHAR_EQUIP_SLOTS]);
            let msk_t = Tensor::<1>::from_data(batch_mask.as_slice(), device)
                .reshape([bsz, ACTION_SPACE_SIZE]);

            // Zero-covariate-shift `V_pub` evaluation!
            let (lp_t, val_t) = net.forward_search(obs_t, tok_t, eq_t, msk_t);
            let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1)], 1);
            let packed_vec: Vec<f32> = packed.into_data().try_to_vec().unwrap();
            let stride = ACTION_SPACE_SIZE + 1;

            for (bi, &h) in batch_hashes.iter().enumerate() {
                let row = &packed_vec[bi * stride..(bi + 1) * stride];
                let mut lp_arr = [0.0f32; ACTION_SPACE_SIZE];
                lp_arr.copy_from_slice(&row[..ACTION_SPACE_SIZE]);
                eval_cache.insert(h, (lp_arr, row[ACTION_SPACE_SIZE]));
            }

            for p in &pending {
                let row = &packed_vec[p.batch_slot * stride..(p.batch_slot + 1) * stride];
                let lrow = &row[..ACTION_SPACE_SIZE];
                let val = row[ACTION_SPACE_SIZE];
                tree.expand_node(p.leaf_node, lrow, p.bits, val);
                tree.backup(&p.path, p.leaf_actor, val);
            }
        }

        // Halve surviving root candidates using Gumbel completed-Q score: `logit(a) + sigma(Q(a))`
        let max_visits = candidates
            .iter()
            .map(|&(_, ei)| tree.edges[ei].visits)
            .max()
            .unwrap_or(0);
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
            let s1 = root_lp[a1] + gumbel_sigma(q1, max_visits);
            let s2 = root_lp[a2] + gumbel_sigma(q2, max_visits);
            s2.total_cmp(&s1)
        });
        let keep = m_cur.div_ceil(2).max(1);
        candidates.truncate(keep);
    }

    candidates.first().map(|&(a, _)| a).unwrap_or(first_legal)
}
