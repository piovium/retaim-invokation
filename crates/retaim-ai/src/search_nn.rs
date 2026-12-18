// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Batched Multi-World Belief-PUCT (ISMCTS) neural-guided test-time search.
//
// Runs K determinized hidden-information worlds in lockstep so every leaf-evaluation round
// executes as a single batched `RetaimNet::forward_search` call (using the learned Belief head
// fed into the Oracle Critic for information-set-consistent public value estimation).

use burn::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::card_def::Registry;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_observation};
use retaim_core::engine::{determinize_for_observer, legal_action_mask, step};
use retaim_core::rng::MinStdRng;
use retaim_core::state::GameState;

use crate::model::RetaimNet;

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
    value_sum: f32,
    child: i32, // -1 = uncreated
}

#[derive(Clone)]
struct Node {
    state: GameState,
    actor: u8,
    expanded: bool,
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

    /// Walk from root down to an unexpanded or terminal leaf, returning `(path, leaf_node_idx)`.
    fn select_leaf(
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
            let total_visits: u32 = self.edges[e_start..e_end].iter().map(|e| e.visits).sum();
            let sqrt_n = ((total_visits + 1) as f32).sqrt();

            let mut best_abs_edge = e_start;
            let mut best_score = f32::NEG_INFINITY;
            for (rel_ei, edge) in self.edges[e_start..e_end].iter().enumerate() {
                let abs_ei = e_start + rel_ei;
                let q = if edge.visits > 0 {
                    edge.value_sum / (edge.visits as f32)
                } else {
                    0.0
                };
                let u = c_puct * edge.prior * sqrt_n / (1.0 + edge.visits as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_abs_edge = abs_ei;
                }
            }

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
                let mut child_node = Node::new(next_state);
                if next_state.is_terminal() {
                    // Store terminal value relative to `child_node.actor` (fallback cur_actor)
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

    fn expand_node(
        &mut self,
        node_idx: usize,
        log_probs_row: &[f32],
        mask_row: &[bool; ACTION_SPACE_SIZE],
    ) {
        if self.nodes[node_idx].expanded || self.nodes[node_idx].terminal_value.is_some() {
            return;
        }
        let mut max_lp = f32::NEG_INFINITY;
        for (a, &ok) in mask_row.iter().enumerate() {
            let lp = log_probs_row[a];
            if ok && lp.is_finite() && lp > max_lp {
                max_lp = lp;
            }
        }
        let mut sum = 0.0f32;
        let edge_start = self.edges.len();
        for (a, &ok) in mask_row.iter().enumerate() {
            if ok {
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
                    value_sum: 0.0,
                    child: -1,
                });
            }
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
            edge.visits += 1;
            edge.value_sum += val;
        }
    }
}

/// Run lockstep batched Belief-PUCT across `cfg.num_worlds` determinized worlds
/// and return the highest-visit legal RL action index `0..ACTION_SPACE_SIZE`.
pub fn belief_puct_search(
    reg: &Registry,
    state: &GameState,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
) -> usize {
    let mut root_mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(reg, state, &mut root_mask);

    // Fast shortcut if only 1 legal action exists (e.g. forced switch with 1 alive standby)
    let mut single_legal = None;
    let mut legal_count = 0usize;
    for (idx, &ok) in root_mask.iter().enumerate() {
        if ok {
            single_legal = Some(idx);
            legal_count += 1;
        }
    }
    if legal_count <= 1 {
        return single_legal.unwrap_or(57);
    }

    let k = cfg.num_worlds.max(1);
    let sims = cfg.sims_per_world.max(1);
    let observer = state.current_actor().unwrap_or(0);
    let mut rng = MinStdRng::new(seed.max(1));

    let mut trees: Vec<WorldTree> = (0..k)
        .map(|_| {
            let det = determinize_for_observer(state, observer, &mut rng);
            WorldTree::new(det, sims + 4)
        })
        .collect();

    // Reusable per-round batch buffers (allocated once per search call)
    let mut paths: Vec<Vec<(usize, usize)>> = (0..k).map(|_| Vec::with_capacity(16)).collect();
    let mut pending: Vec<(usize, usize)> = Vec::with_capacity(k);
    let mut pending_masks: Vec<[bool; ACTION_SPACE_SIZE]> = Vec::with_capacity(k);
    let mut batch_obs = Vec::with_capacity(k * ACTOR_OBS_DIM);
    let mut batch_tok = Vec::with_capacity(k * NUM_ENTITY_TOKENS);
    let mut batch_mask = Vec::with_capacity(k * ACTION_SPACE_SIZE);
    let mut tmp_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tmp_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut tmp_priv = [0.0f32; PRIVILEGED_DIM];
    let mut tmp_mask = [false; ACTION_SPACE_SIZE];

    // Round 0 expands the root across all K worlds; rounds 1..=sims execute `sims` real child rollouts.
    for _ in 0..=sims {
        pending.clear();
        pending_masks.clear();
        batch_obs.clear();
        batch_tok.clear();
        batch_mask.clear();

        for w in 0..k {
            let leaf = trees[w].select_leaf(reg, cfg.c_puct, &mut paths[w]);
            if let Some(tval) = trees[w].nodes[leaf].terminal_value {
                let l_actor = trees[w].nodes[leaf].actor;
                trees[w].backup(&paths[w], l_actor, tval);
            } else if !trees[w].nodes[leaf].expanded {
                encode_observation(
                    reg,
                    &trees[w].nodes[leaf].state,
                    &mut tmp_obs,
                    &mut tmp_tok,
                    &mut tmp_priv,
                    &mut tmp_mask,
                );
                batch_obs.extend_from_slice(&tmp_obs);
                batch_tok.extend_from_slice(&tmp_tok);
                batch_mask.extend(tmp_mask.iter().map(|&b| if b { 1.0f32 } else { 0.0f32 }));
                pending.push((w, leaf));
                pending_masks.push(tmp_mask);
            }
        }

        if pending.is_empty() {
            continue;
        }
        let bsz = pending.len();
        let obs_t =
            Tensor::<1>::from_data(batch_obs.as_slice(), device).reshape([bsz, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(batch_tok.as_slice(), device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let msk_t =
            Tensor::<1>::from_data(batch_mask.as_slice(), device).reshape([bsz, ACTION_SPACE_SIZE]);

        // Single batched forward pass + single combined GPU->CPU readback across all K determinized worlds!
        let (lp_t, val_t) = net.forward_search(obs_t, tok_t, msk_t);
        let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1)], 1);
        let packed_vec: Vec<f32> = packed.into_data().try_to_vec().unwrap();
        let stride = ACTION_SPACE_SIZE + 1;

        for (bi, &(w, leaf)) in pending.iter().enumerate() {
            let row = &packed_vec[bi * stride..(bi + 1) * stride];
            let lrow = &row[..ACTION_SPACE_SIZE];
            let val = row[ACTION_SPACE_SIZE];
            trees[w].expand_node(leaf, lrow, &pending_masks[bi]);
            let l_actor = trees[w].nodes[leaf].actor;
            trees[w].backup(&paths[w], l_actor, val);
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

    let mut best_action = single_legal.unwrap_or(57);
    let mut best_visits = 0u32;
    let mut best_q = f32::NEG_INFINITY;
    let mut best_prior = f32::NEG_INFINITY;
    for (idx, &ok) in root_mask.iter().enumerate() {
        if !ok {
            continue;
        }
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
