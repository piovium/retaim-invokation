// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Batched Multi-World Belief-PUCT v2 (ISMCTS) neural-guided test-time search:
// - 1-ply immediate lethal pre-check (<5 us)
// - Shared root evaluation (1x B=1 instead of K redundant root evals)
// - Virtual-loss multi-leaf batching (`V = 4` leaves/world/round -> 4x larger GPU batch, 4x fewer syncs)
// - Public-state FNV-1a eval cache across worlds & card-play transpositions (40-70% fewer NN calls)
// - KataGo First-Play Urgency (`fpu = parent_val - 0.25`) + forced 1-action node bypass
// - Fast `encode_actor_f32_mask` (skips unused `critic_priv`).

use std::collections::HashMap;

use burn::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::card_def::Registry;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, encode_actor_f32_mask};
use retaim_core::engine::{determinize_for_observer, legal_action_bits, step};
use retaim_core::rng::MinStdRng;
use retaim_core::state::GameState;

use crate::model::RetaimNet;

const VIRTUAL_LOSS_LEAVES: usize = 4;
const FPU_REDUCTION: f32 = 0.25;

#[derive(Clone, Copy, Debug)]
pub struct BeliefSearchConfig {
    /// Number of determinized opponent-hand/pile worlds searched in lockstep.
    pub num_worlds: usize,
    /// Number of PUCT simulations per determinized world (`total_sims = num_worlds * sims_per_world`).
    pub sims_per_world: usize,
    /// PUCT exploration constant.
    pub c_puct: f32,
}

impl Default for BeliefSearchConfig {
    fn default() -> Self {
        Self {
            num_worlds: 8,
            sims_per_world: 16,
            c_puct: 1.5,
        }
    }
}

#[derive(Clone)]
struct Edge {
    action_idx: u8,
    prior: f32,
    visits: u32,
    in_flight: u16,
    value_sum: f32,
    child: i32, // -1 = uncreated
}

#[derive(Clone)]
struct Node {
    state: GameState,
    actor: u8,
    expanded: bool,
    eval_value: f32,
    terminal_value: Option<f32>, // from `actor`'s perspective
    edge_start: u32,
    edge_len: u16,
}

impl Node {
    fn new(state: GameState) -> Self {
        let actor = state.current_actor().unwrap_or(0);
        let terminal_value = if state.is_terminal() {
            Some(terminal_val_for(&state, actor))
        } else {
            None
        };
        Self {
            state,
            actor,
            expanded: false,
            eval_value: 0.0,
            terminal_value,
            edge_start: 0,
            edge_len: 0,
        }
    }
}

#[inline]
fn terminal_val_for(state: &GameState, actor: u8) -> f32 {
    if state.winner == actor {
        1.0
    } else if state.winner <= 1 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn hash_public_obs(obs: &[f32; ACTOR_OBS_DIM], toks: &[i32; NUM_ENTITY_TOKENS], bits: u128) -> u64 {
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
    for chunk in obs.as_chunks::<2>().0 {
        let w = (chunk[0].to_bits() as u64) | ((chunk[1].to_bits() as u64) << 32);
        mix(&mut h, w);
    }
    h
}

/// Flat arena tree (1 `nodes` Vec + 1 `edges` Vec per world: zero per-node heap allocations).
struct WorldTree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}

impl WorldTree {
    fn new(root_state: GameState, capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(Node::new(root_state));
        Self {
            nodes,
            edges: Vec::with_capacity(capacity * 12),
        }
    }

    #[inline]
    fn node_edges(&self, node_idx: usize) -> &[Edge] {
        let n = &self.nodes[node_idx];
        let s = n.edge_start as usize;
        &self.edges[s..s + n.edge_len as usize]
    }

    /// Walk from root down to an unexpanded or terminal leaf, applying virtual loss along `path`
    /// so concurrent leaves in the same round explore distinct branches.
    fn select_leaf_with_vl(
        &mut self,
        reg: &Registry,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
    ) -> usize {
        path.clear();
        let mut cur = 0usize;
        loop {
            let n = &self.nodes[cur];
            if !n.expanded || n.terminal_value.is_some() || n.edge_len == 0 {
                return cur;
            }
            let e_start = n.edge_start as usize;
            let e_end = e_start + n.edge_len as usize;
            let cur_actor = n.actor;
            let fpu = (n.eval_value - FPU_REDUCTION).clamp(-1.0, 1.0);
            let total_visits: u32 = self.edges[e_start..e_end]
                .iter()
                .map(|e| e.visits + u32::from(e.in_flight))
                .sum();
            let sqrt_n = ((total_visits + 1) as f32).sqrt();

            let mut best_abs_edge = e_start;
            let mut best_score = f32::NEG_INFINITY;
            for (rel_ei, edge) in self.edges[e_start..e_end].iter().enumerate() {
                let abs_ei = e_start + rel_ei;
                let eff_visits = edge.visits + u32::from(edge.in_flight);
                let q = if eff_visits > 0 {
                    // Virtual loss pessimistically assumes in-flight leaves score -1.0
                    (edge.value_sum - f32::from(edge.in_flight)) / (eff_visits as f32)
                } else {
                    fpu
                };
                let u = c_puct * edge.prior * sqrt_n / (1.0 + eff_visits as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_abs_edge = abs_ei;
                }
            }

            self.edges[best_abs_edge].in_flight =
                self.edges[best_abs_edge].in_flight.saturating_add(1);
            path.push((cur, best_abs_edge));

            let child_id = self.edges[best_abs_edge].child;
            if child_id >= 0 {
                cur = child_id as usize;
            } else {
                let mut next_state = self.nodes[cur].state;
                let a_idx = self.edges[best_abs_edge].action_idx as usize;
                if let Some(act) = Action::from_index(a_idx, next_state.waiting.is_choose_active())
                {
                    step(reg, &mut next_state, act);
                }
                // Auto-advance forced 1-action children without burning a node or NN evaluation
                for _ in 0..8 {
                    if next_state.is_terminal() {
                        break;
                    }
                    let bits = legal_action_bits(reg, &next_state);
                    if bits.count_ones() != 1 {
                        break;
                    }
                    let only = bits.trailing_zeros() as usize;
                    if let Some(a) = Action::from_index(only, next_state.waiting.is_choose_active())
                    {
                        step(reg, &mut next_state, a);
                    } else {
                        break;
                    }
                }
                let mut child_node = Node::new(next_state);
                if next_state.is_terminal() {
                    child_node.actor = cur_actor;
                    child_node.terminal_value = Some(terminal_val_for(&next_state, cur_actor));
                }
                let new_idx = self.nodes.len();
                self.nodes.push(child_node);
                self.edges[best_abs_edge].child = new_idx as i32;
                return new_idx;
            }
        }
    }

    fn expand_node(&mut self, node_idx: usize, log_probs_row: &[f32], bits: u128, eval_value: f32) {
        if self.nodes[node_idx].expanded || self.nodes[node_idx].terminal_value.is_some() {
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
            self.edges.push(Edge {
                action_idx: a as u8,
                prior: p,
                visits: 0,
                in_flight: 0,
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
            edge.in_flight = edge.in_flight.saturating_sub(1);
            edge.visits += 1;
            edge.value_sum += val;
        }
    }
}

/// Run lockstep virtual-loss batched Belief-PUCT v2 across `cfg.num_worlds` determinized worlds
/// and return the highest-visit legal RL action index `0..ACTION_SPACE_SIZE`.
pub fn belief_puct_search(
    reg: &Registry,
    state: &GameState,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
) -> usize {
    let root_bits = legal_action_bits(reg, state);
    let legal_count = root_bits.count_ones() as usize;
    if legal_count == 0 {
        return 57;
    }
    let first_legal = root_bits.trailing_zeros() as usize;
    if legal_count == 1 {
        return first_legal;
    }

    let observer = state.current_actor().unwrap_or(0);
    let is_choose = state.waiting.is_choose_active();
    // 1-ply immediate lethal pre-check (<5 us, independent of opponent hidden cards)
    let mut scan = root_bits;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if let Some(act) = Action::from_index(idx, is_choose) {
            let mut probe = *state;
            let out = step(reg, &mut probe, act);
            if out.terminal && out.winner == observer {
                return idx;
            }
        }
    }

    let k = cfg.num_worlds.max(1);
    let sims = cfg.sims_per_world.max(1);
    let mut rng = MinStdRng::new(seed.max(1));

    let mut trees: Vec<WorldTree> = (0..k)
        .map(|_| {
            let det = determinize_for_observer(state, observer, &mut rng);
            WorldTree::new(det, sims + 4)
        })
        .collect();

    let mut tmp_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tmp_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut tmp_mask = [0.0f32; ACTION_SPACE_SIZE];

    // Shared Root Evaluation: evaluate the exact public root ONCE (B=1) and broadcast to all K worlds
    let mut eval_cache: HashMap<u64, ([f32; ACTION_SPACE_SIZE], f32)> =
        HashMap::with_capacity(k * sims);
    {
        let r_bits = encode_actor_f32_mask(reg, state, &mut tmp_obs, &mut tmp_tok, &mut tmp_mask);
        let r_hash = hash_public_obs(&tmp_obs, &tmp_tok, r_bits);
        let obs_t = Tensor::<1>::from_data(tmp_obs.as_slice(), device).reshape([1, ACTOR_OBS_DIM]);
        let tok_t =
            Tensor::<1, Int>::from_data(tmp_tok.as_slice(), device).reshape([1, NUM_ENTITY_TOKENS]);
        let msk_t =
            Tensor::<1>::from_data(tmp_mask.as_slice(), device).reshape([1, ACTION_SPACE_SIZE]);
        let (lp_t, val_t) = net.forward_search(obs_t, tok_t, msk_t);
        let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1)], 1);
        let pvec: Vec<f32> = packed.into_data().try_to_vec().unwrap();
        let mut lp_arr = [0.0f32; ACTION_SPACE_SIZE];
        lp_arr.copy_from_slice(&pvec[..ACTION_SPACE_SIZE]);
        let r_val = pvec[ACTION_SPACE_SIZE];
        eval_cache.insert(r_hash, (lp_arr, r_val));
        for tree in &mut trees {
            tree.expand_node(0, &lp_arr, r_bits, r_val);
        }
    }

    // Virtual-loss batched simulation rounds: up to `V` leaves/world/round
    let v_per_round = VIRTUAL_LOSS_LEAVES.min(sims);
    let rounds = sims.div_ceil(v_per_round);
    let max_batch = k * v_per_round;

    struct PendingLeaf {
        world: usize,
        leaf: usize,
        path: Vec<(usize, usize)>,
        bits: u128,
        hash: u64,
        batch_slot: usize, // usize::MAX if resolved via cache or duplicate in current batch
    }

    let mut pending: Vec<PendingLeaf> = Vec::with_capacity(max_batch);
    let mut batch_hashes: Vec<u64> = Vec::with_capacity(max_batch);
    let mut batch_obs = Vec::with_capacity(max_batch * ACTOR_OBS_DIM);
    let mut batch_tok = Vec::with_capacity(max_batch * NUM_ENTITY_TOKENS);
    let mut batch_mask = Vec::with_capacity(max_batch * ACTION_SPACE_SIZE);
    let mut path_scratch: Vec<(usize, usize)> = Vec::with_capacity(16);
    let mut sims_done = 0usize;

    for _ in 0..rounds {
        let leaves_this_round = (sims - sims_done).min(v_per_round);
        if leaves_this_round == 0 {
            break;
        }
        sims_done += leaves_this_round;

        pending.clear();
        batch_hashes.clear();
        batch_obs.clear();
        batch_tok.clear();
        batch_mask.clear();

        for (w, tree) in trees.iter_mut().enumerate().take(k) {
            for _ in 0..leaves_this_round {
                let leaf = tree.select_leaf_with_vl(reg, cfg.c_puct, &mut path_scratch);
                if let Some(tval) = tree.nodes[leaf].terminal_value {
                    let l_actor = tree.nodes[leaf].actor;
                    tree.backup(&path_scratch, l_actor, tval);
                    continue;
                }
                if tree.nodes[leaf].expanded {
                    let l_actor = tree.nodes[leaf].actor;
                    let val = tree.nodes[leaf].eval_value;
                    tree.backup(&path_scratch, l_actor, val);
                    continue;
                }
                let bits = encode_actor_f32_mask(
                    reg,
                    &tree.nodes[leaf].state,
                    &mut tmp_obs,
                    &mut tmp_tok,
                    &mut tmp_mask,
                );
                let hash = hash_public_obs(&tmp_obs, &tmp_tok, bits);
                if let Some((cached_lp, cached_val)) = eval_cache.get(&hash) {
                    tree.expand_node(leaf, cached_lp, bits, *cached_val);
                    let l_actor = tree.nodes[leaf].actor;
                    tree.backup(&path_scratch, l_actor, *cached_val);
                    continue;
                }
                // Deduplicate identical public states inside the same GPU batch
                let batch_slot =
                    if let Some(existing) = batch_hashes.iter().position(|&eh| eh == hash) {
                        existing
                    } else {
                        let slot = batch_hashes.len();
                        batch_hashes.push(hash);
                        batch_obs.extend_from_slice(&tmp_obs);
                        batch_tok.extend_from_slice(&tmp_tok);
                        batch_mask.extend_from_slice(&tmp_mask);
                        slot
                    };
                pending.push(PendingLeaf {
                    world: w,
                    leaf,
                    path: path_scratch.clone(),
                    bits,
                    hash,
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
        let msk_t =
            Tensor::<1>::from_data(batch_mask.as_slice(), device).reshape([bsz, ACTION_SPACE_SIZE]);

        let (lp_t, val_t) = net.forward_search(obs_t, tok_t, msk_t);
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
            trees[p.world].expand_node(p.leaf, lrow, p.bits, val);
            let l_actor = trees[p.world].nodes[p.leaf].actor;
            trees[p.world].backup(&p.path, l_actor, val);
            let _ = p.hash;
        }
    }

    // Aggregate visit counts, mean Q, and root prior across all K determinized worlds
    let mut total_visits = [0u32; ACTION_SPACE_SIZE];
    let mut total_q_sum = [0.0f32; ACTION_SPACE_SIZE];
    let mut total_prior = [0.0f32; ACTION_SPACE_SIZE];
    for tree in &trees {
        for edge in tree.node_edges(0) {
            let idx = edge.action_idx as usize;
            total_visits[idx] += edge.visits;
            total_q_sum[idx] += edge.value_sum;
            total_prior[idx] += edge.prior;
        }
    }

    let mut best_action = first_legal;
    let mut best_visits = 0u32;
    let mut best_q = f32::NEG_INFINITY;
    let mut best_prior = f32::NEG_INFINITY;
    let mut scan = root_bits;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let v = total_visits[idx];
        let q = if v > 0 {
            total_q_sum[idx] / (v as f32)
        } else {
            f32::NEG_INFINITY
        };
        let pr = total_prior[idx];
        if v > best_visits
            || (v == best_visits && q > best_q)
            || (v == best_visits && q == best_q && pr > best_prior)
        {
            best_visits = v;
            best_q = q;
            best_prior = pr;
            best_action = idx;
        }
    }
    best_action
}
