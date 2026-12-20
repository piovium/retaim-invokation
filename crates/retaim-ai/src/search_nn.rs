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
use rayon::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOP_32_STAPLE_IDS,
    encode_actor_f32_mask, staple_index_for_def,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::defs::RegistryV2;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::rl::{reroll_keep_mask_to_pool, reroll_preset_to_keep_mask_v2};
use retaim_core::v2::state::{
    CardInst, DicePoolV2, GameStateV2, MAX_HANDS, MAX_PILE, RngV2, WaitingV2,
};
use retaim_core::v2::types::{DefIdx, DiceKind, PhaseKind};

use crate::model::RetaimNet;

const FPU_REDUCTION: f32 = 0.25;
const DEFAULT_MAX_CONSIDERED_ACTIONS: usize = 8;
const MAX_WAVE_LEAVES: usize = 64;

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
    in_flight: u16,
    avail_count: u32,
    value_sum: f32,
    child: i32,     // -1 = uncreated
    next_edge: i32, // -1 = end of linked edge list for owning SoNode
}

#[derive(Clone)]
struct SoNode {
    actor: u8,
    expanded: bool,
    eval_value: f32,
    first_edge: i32,
    seen_bits: u128,
}

impl SoNode {
    fn new(actor: u8) -> Self {
        Self {
            actor,
            expanded: false,
            eval_value: 0.0,
            first_edge: -1,
            seen_bits: 0,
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

    fn expand_node(
        &mut self,
        node_idx: usize,
        actor: u8,
        log_probs_row: &[f32],
        bits: u128,
        eval_value: f32,
    ) {
        let was_expanded = self.nodes[node_idx].expanded;
        if was_expanded && self.nodes[node_idx].actor != actor {
            return;
        }
        let missing = bits & !self.nodes[node_idx].seen_bits;
        if was_expanded && missing == 0 {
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
        let mut head = self.nodes[node_idx].first_edge;
        let mut scan = missing;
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
            let ei = self.edges.len() as i32;
            self.edges.push(SoEdge {
                action_idx: a as u8,
                prior: p,
                visits: 0,
                in_flight: 0,
                avail_count: 0,
                value_sum: 0.0,
                child: -1,
                next_edge: head,
            });
            head = ei;
        }
        let node = &mut self.nodes[node_idx];
        node.first_edge = head;
        node.seen_bits |= missing;
        if !was_expanded {
            node.actor = actor;
            node.eval_value = if eval_value.is_finite() {
                eval_value.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            node.expanded = true;
        }
    }

    /// Find root edge index for `action_idx`.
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

    /// Step a determinized world from a chosen root edge down through the shared SO-ISMCTS tree
    /// until reaching an unexpanded node or terminal state.
    /// Returns `(expand_target_opt, leaf_state, leaf_actor, terminal_val_opt)`.
    fn descend_from_root_edge(
        &mut self,
        reg: &RegistryV2,
        mut det_game: GameV2,
        root_edge_idx: usize,
        c_puct: f32,
        path: &mut Vec<(usize, usize)>,
    ) -> (Option<usize>, GameV2, u8, Option<f32>) {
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
            return (None, det_game, root_actor, Some(tv));
        }

        let mut cur = if self.edges[root_edge_idx].child >= 0 {
            self.edges[root_edge_idx].child as usize
        } else {
            let new_idx = self.nodes.len();
            let next_actor = det_game.state.current_actor().unwrap_or(0);
            self.nodes.push(SoNode::new(next_actor));
            self.edges[root_edge_idx].child = new_idx as i32;
            return (Some(new_idx), det_game, next_actor, None);
        };

        // Depth >= 1: SO-ISMCTS availability-weighted PUCT over edges legal in THIS determinization
        for _ in 0..48 {
            let cur_actor = det_game.state.current_actor().unwrap_or(0);
            let n_expanded = self.nodes[cur].expanded;
            let first_edge = self.nodes[cur].first_edge;
            if !n_expanded {
                let expand_target = if self.nodes[cur].actor == cur_actor {
                    Some(cur)
                } else {
                    None
                };
                return (expand_target, det_game, cur_actor, None);
            }
            if first_edge < 0 || self.nodes[cur].actor != cur_actor {
                return (None, det_game, cur_actor, None);
            }

            let cur_bits = det_game.legal_action_bits(reg);
            if cur_bits == 0 {
                return (None, det_game, cur_actor, Some(0.0));
            }
            if (cur_bits & !self.nodes[cur].seen_bits) != 0 {
                return (Some(cur), det_game, cur_actor, None);
            }
            let fpu = (self.nodes[cur].eval_value - FPU_REDUCTION).clamp(-1.0, 1.0);

            let mut best_edge: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            let mut legal_avail_total = 0u32;
            let mut e_cursor = first_edge;
            while e_cursor >= 0 {
                let ei = e_cursor as usize;
                let edge = &mut self.edges[ei];
                if ((cur_bits >> edge.action_idx) & 1) != 0 {
                    edge.avail_count += 1;
                    legal_avail_total += edge.visits + u32::from(edge.in_flight);
                }
                e_cursor = edge.next_edge;
            }
            let sqrt_n = ((legal_avail_total + 1) as f32).sqrt();

            let mut e_cursor = first_edge;
            while e_cursor >= 0 {
                let ei = e_cursor as usize;
                let edge = &self.edges[ei];
                e_cursor = edge.next_edge;
                if ((cur_bits >> edge.action_idx) & 1) == 0 {
                    continue;
                }
                let eff_visits = edge.visits + u32::from(edge.in_flight);
                let q = if eff_visits > 0 {
                    (edge.value_sum - f32::from(edge.in_flight)) / (eff_visits as f32)
                } else {
                    fpu
                };
                let avail_scale = ((edge.avail_count.max(1) as f32).sqrt()).min(sqrt_n);
                let u = c_puct * edge.prior * avail_scale / (1.0 + eff_visits as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_edge = Some(ei);
                }
            }

            let Some(chosen_edge) = best_edge else {
                return (None, det_game, cur_actor, None);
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
                return (None, det_game, cur_actor, Some(tv));
            }

            let child_id = self.edges[chosen_edge].child;
            if child_id >= 0 {
                cur = child_id as usize;
            } else {
                let new_idx = self.nodes.len();
                let next_actor = det_game.state.current_actor().unwrap_or(0);
                self.nodes.push(SoNode::new(next_actor));
                self.edges[chosen_edge].child = new_idx as i32;
                return (Some(new_idx), det_game, next_actor, None);
            }
        }

        let actor = det_game.state.current_actor().unwrap_or(0);
        (None, det_game, actor, None)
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
    let me = (observer & 1) as usize;
    let opp = me ^ 1;
    // Always reseed RNG per determinization so rerolls, future rolls, and random draws vary across worlds.
    det.state.rng = RngV2::new_exact(rng.next_u32().max(1));

    // 1. Sample opponent dice from Belief Head `[0..8]` (trained against `count * 0.25`) while conserving total dice count
    let mut total_dice = det.state.players[opp].dice.total();
    if total_dice == 0 && det.state.phase == PhaseKind::Roll {
        total_dice = 8;
    }
    if total_dice > 0 {
        let mut weights = [0.0f32; 8];
        let mut w_sum = 0.0f32;
        for (dst, &raw) in weights.iter_mut().zip(root_belief[..8].iter()) {
            let w = if raw.is_finite() {
                raw.clamp(0.0, 4.0) * 4.0 + 0.05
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
    let fallback_card = reg.find_entity(332004).unwrap_or(0);
    let mut unattached_count = 0usize;
    let mut all_unattached_placeholder = true;
    {
        let p_opp = &det.state.players[opp];
        for c in p_opp.hands.as_slice().iter().chain(p_opp.pile.as_slice()) {
            let has_att = p_opp.attachments.iter().any(|a| a.host_uid == c.uid);
            if !has_att {
                unattached_count += 1;
                if c.def_idx != fallback_card {
                    all_unattached_placeholder = false;
                    break;
                }
            }
        }
    }
    let all_placeholder = (total >= 3
        || (total >= 1 && det.state.players[opp].initial_pile_defs.is_empty()))
        && unattached_count > 0
        && all_unattached_placeholder;
    if all_placeholder {
        let mut cands = [(0.0f32, 0 as DefIdx); 70];
        let mut n_cands = 0usize;
        for (si, &sid) in TOP_32_STAPLE_IDS.iter().enumerate() {
            if let Some(def_idx) = reg.find_entity(sid) {
                let w = 0.25 + 3.0 * sigmoid(root_belief[32 + si]);
                for _ in 0..2 {
                    if n_cands < cands.len() {
                        let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                        cands[n_cands] = (-u.ln() / w, def_idx);
                        n_cands += 1;
                    }
                }
            }
        }
        for ch in &det.state.players[opp].characters {
            let cidx = usize::from(ch.def_idx);
            if cidx < reg.characters.len() {
                let talent_oid = 200_000 + reg.characters[cidx].official_id * 10 + 1;
                if let Some(def_idx) = reg.find_entity(talent_oid) {
                    let w = 1.5f32;
                    for _ in 0..2 {
                        if n_cands < cands.len() {
                            let u =
                                ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                            cands[n_cands] = (-u.ln() / w, def_idx);
                            n_cands += 1;
                        }
                    }
                }
            }
        }
        if n_cands > 0 {
            cands[..n_cands].sort_by(|a, b| a.0.total_cmp(&b.0));
            let p_opp = &mut det.state.players[opp];
            let mut hand_attached = [false; MAX_HANDS];
            let mut pile_attached = [false; MAX_PILE];
            for (i, hc) in p_opp.hands.as_slice().iter().enumerate() {
                hand_attached[i] = p_opp.attachments.iter().any(|a| a.host_uid == hc.uid);
            }
            for (i, pc) in p_opp.pile.as_slice().iter().enumerate() {
                pile_attached[i] = p_opp.attachments.iter().any(|a| a.host_uid == pc.uid);
            }
            let mut k = 0usize;
            for (i, hc) in p_opp.hands.as_mut_slice().iter_mut().enumerate() {
                if !hand_attached[i] && k < n_cands {
                    hc.def_idx = cands[k].1;
                    k += 1;
                }
            }
            for (i, pc) in p_opp.pile.as_mut_slice().iter_mut().enumerate() {
                if !pile_attached[i] && k < n_cands {
                    pc.def_idx = cands[k].1;
                    k += 1;
                }
            }
            p_opp.listen_dirty = true;
        }
    } else if hand_len > 0 && pile_len > 0 && total <= MAX_HANDS + MAX_PILE {
        // Preserve cards hosting attachments in their current zone so attached UIDs never teleport.
        let p_opp = &mut det.state.players[opp];
        let mut hand_attached = [false; MAX_HANDS];
        let mut pile_attached = [false; MAX_PILE];
        let mut keyed = [(0.0f32, CardInst::default()); MAX_HANDS + MAX_PILE];
        let mut idx = 0usize;
        for (i, &hc) in p_opp.hands.as_slice().iter().enumerate() {
            let has_att = p_opp.attachments.iter().any(|a| a.host_uid == hc.uid);
            hand_attached[i] = has_att;
            if !has_att {
                let w = staple_index_for_def(reg, hc.def_idx)
                    .map_or(1.0, |si| 1.0 + 3.0 * sigmoid(root_belief[32 + si]));
                let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                keyed[idx] = (-u.ln() / w, hc);
                idx += 1;
            }
        }
        for (i, &pc) in p_opp.pile.as_slice().iter().enumerate() {
            let has_att = p_opp.attachments.iter().any(|a| a.host_uid == pc.uid);
            pile_attached[i] = has_att;
            if !has_att {
                let w = staple_index_for_def(reg, pc.def_idx)
                    .map_or(1.0, |si| 1.0 + 3.0 * sigmoid(root_belief[32 + si]));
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
    det
}

/// Bounded-prior Sequential Halving ranking score.
/// Caps relative log-prob penalty to `[-4, 0]` and decays prior influence as visits grow
/// so collapsed priors (`Δlp ≈ 15..20`) can never veto a demonstrably higher-Q move.
#[inline]
fn halving_score(rel_lp: f32, q: f32, visits: u32, max_visits: u32) -> f32 {
    let bounded_lp = rel_lp.clamp(-4.0, 0.0);
    if visits == 0 {
        return q + 0.1 * bounded_lp;
    }
    let prior_w = 0.08 / (1.0 + (max_visits as f32) / 4.0);
    let lcb = 0.12 / (visits as f32).sqrt();
    q - lcb + prior_w * bounded_lp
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

/// Collapse equivalent `RerollDice` presets (`90..104`) that reroll the exact same `DicePoolV2`,
/// retaining the highest-logit representative and aggregating log-prob (LSE) and edge prior mass.
fn dedup_reroll_candidates(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    root_lp: &mut [f32; ACTION_SPACE_SIZE],
    tree: &mut SoTree,
    candidates: &mut Vec<(usize, usize)>,
) {
    let obs_dice = game.state.players[(observer & 1) as usize].dice;
    let mut groups: HashMap<[u8; 7], Vec<(usize, usize)>> = HashMap::new();
    let mut kept: Vec<(usize, usize)> = Vec::with_capacity(candidates.len());

    for &(a, ei) in candidates.iter() {
        if (90..104).contains(&a) {
            let keep_mask =
                reroll_preset_to_keep_mask_v2(reg, &game.state, observer, (a - 90) as u8);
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
            if lp > best_lp {
                best_lp = lp;
                best_a = a;
                best_ei = ei;
            }
        }
        root_lp[best_a] = log_sum_exp(&lps);
        tree.edges[best_ei].prior = prior_sum;
        kept.push((best_a, best_ei));
    }

    *candidates = kept;
}

#[inline]
fn lethal_dfs_priority(action_idx: usize) -> u8 {
    match action_idx {
        3..=6 | 109 => 0,
        7..=46 => 1,
        47..=56 => 2,
        0..=2 => 3,
        _ => 4,
    }
}

/// Deterministic bounded DFS over zero-RNG, zero-draw, observer-only fast actions
/// ending in a guaranteed combat kill. Never peeks opponent hidden state or RNG draws.
fn fast_action_lethal_dfs(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    max_depth: usize,
    max_nodes: usize,
    time_cap: Instant,
) -> Option<usize> {
    if !matches!(game.state.waiting, WaitingV2::Action { who } if who == observer) {
        return None;
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        reg: &RegistryV2,
        cur: &GameV2,
        observer: u8,
        depth: usize,
        max_depth: usize,
        nodes_left: &mut usize,
        time_cap: Instant,
    ) -> Option<usize> {
        if *nodes_left == 0 || depth >= max_depth || Instant::now() >= time_cap {
            return None;
        }
        let bits = cur.legal_action_bits(reg);
        let mut acts = Vec::with_capacity(bits.count_ones() as usize);
        let mut scan = bits;
        while scan != 0 {
            let idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if idx == 57 {
                continue; // skip DeclareEnd
            }
            acts.push(idx);
        }
        acts.sort_by_key(|&a| lethal_dfs_priority(a));

        let p0_pile = cur.state.players[0].pile.len();
        let p1_pile = cur.state.players[1].pile.len();
        let rng_before = cur.state.rng;
        let mut next = *cur;

        for idx in acts {
            if *nodes_left == 0 || Instant::now() >= time_cap {
                return None;
            }
            let Some(act) = Action::from_index(idx, cur.state.waiting.is_choose_active()) else {
                continue;
            };
            *nodes_left -= 1;
            cur.clone_into(&mut next);
            let _ = next.step_rl(reg, act);
            if next.state.players[0].pile.len() != p0_pile
                || next.state.players[1].pile.len() != p1_pile
                || next.state.rng != rng_before
            {
                continue;
            }
            let mut valid = true;
            for _ in 0..4 {
                if next.state.is_terminal() {
                    break;
                }
                if !matches!(next.state.waiting, WaitingV2::ChooseActive { .. }) {
                    break;
                }
                let cb = next.legal_action_bits(reg);
                if cb.count_ones() != 1 {
                    break;
                }
                let only = cb.trailing_zeros() as usize;
                let Some(ca) = Action::from_index(only, true) else {
                    valid = false;
                    break;
                };
                next.step_rl(reg, ca);
                if next.state.players[0].pile.len() != p0_pile
                    || next.state.players[1].pile.len() != p1_pile
                    || next.state.rng != rng_before
                {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }
            if next.state.is_terminal() {
                if next.state.winner == observer {
                    return Some(idx);
                }
                continue;
            }
            if depth + 1 < max_depth
                && matches!(next.state.waiting, WaitingV2::Action { who } if who == observer)
                && dfs(
                    reg,
                    &next,
                    observer,
                    depth + 1,
                    max_depth,
                    nodes_left,
                    time_cap,
                )
                .is_some()
            {
                return Some(idx);
            }
        }
        None
    }

    let mut nodes_left = max_nodes;
    dfs(reg, game, observer, 0, max_depth, &mut nodes_left, time_cap)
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
    let mut node_i = tree.edges[root_edge_idx].child;
    while len < MAX_PV_LEN && node_i >= 0 {
        let node = &tree.nodes[node_i as usize];
        if !node.expanded {
            break;
        }
        let mut best_edge: Option<&SoEdge> = None;
        let mut best_q = f32::NEG_INFINITY;
        let mut ei = node.first_edge;
        while ei >= 0 {
            let e = &tree.edges[ei as usize];
            if e.visits > 0 {
                let q = e.value_sum / (e.visits as f32);
                let better = match best_edge {
                    None => true,
                    Some(cur) => {
                        e.visits > cur.visits
                            || (e.visits == cur.visits && q.total_cmp(&best_q).is_gt())
                    }
                };
                if better {
                    best_edge = Some(e);
                    best_q = q;
                }
            }
            ei = e.next_edge;
        }
        let Some(be) = best_edge else {
            break;
        };
        actors[len] = node.actor;
        actions[len] = be.action_idx;
        len += 1;
        node_i = be.child;
    }
    (actors, actions, len as u8)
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
    belief_puct_search_detailed(reg, game, net, device, cfg, seed, deadline).action_idx
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search returning full
/// decision telemetry (`action_idx`, `root_v_pub`, `best_q`, `sims_used`, `used_lethal`).
pub fn belief_puct_search_detailed(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
) -> SearchDecision {
    belief_puct_search_detailed_masked(reg, game, net, device, cfg, seed, deadline, None)
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search accepting an
/// optional authoritative `root_mask_bits` (from live server `pb::Request::Action`) so root
/// selection strictly stays within server-valid actions.
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_detailed_masked(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
) -> SearchDecision {
    let mut root_bits = game.legal_action_bits(reg);
    if let Some(mb) = root_mask_bits {
        let inter = root_bits & mb;
        if inter != 0 {
            root_bits = inter;
        }
    }
    let legal_count = root_bits.count_ones() as usize;
    if legal_count == 0 {
        return SearchDecision {
            action_idx: 57,
            root_v_pub: 0.0,
            best_q: 0.0,
            sims_used: 0,
            unique_evals: 0,
            used_lethal: false,
            top_candidates: [SearchCandidate::default(); MAX_REPORTED_CANDIDATES],
            top_len: 0,
        };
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
        return SearchDecision {
            action_idx: first_legal,
            root_v_pub: 0.0,
            best_q: 0.0,
            sims_used: 0,
            unique_evals: 0,
            used_lethal: false,
            top_candidates,
            top_len: 1,
        };
    }

    let observer = game.state.current_actor().unwrap_or(0);
    let is_choose = game.state.waiting.is_choose_active();
    // 1. 2-pass 1-ply immediate lethal pre-check:
    //    Pass 1 checks direct kills across ALL legal actions; Pass 2 checks forced 1-action follow-ups
    //    ONLY while `observer` is acting or choosing active (never peeking/stepping opponent Action).
    let mut scan = root_bits;
    let mut probe = *game;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if let Some(act) = Action::from_index(idx, is_choose) {
            game.clone_into(&mut probe);
            let out = probe.step_rl(reg, act);
            if out.terminal && out.winner == observer {
                let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
                top_candidates[0] = SearchCandidate {
                    action_idx: idx,
                    visits: 0,
                    q: 1.0,
                    prior: 1.0,
                    ..SearchCandidate::default()
                };
                return SearchDecision {
                    action_idx: idx,
                    root_v_pub: 1.0,
                    best_q: 1.0,
                    sims_used: 0,
                    unique_evals: 0,
                    used_lethal: true,
                    top_candidates,
                    top_len: 1,
                };
            }
        }
    }
    let mut scan = root_bits;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if let Some(act) = Action::from_index(idx, is_choose) {
            game.clone_into(&mut probe);
            let _ = probe.step_rl(reg, act);
            for _ in 0..8 {
                if probe.state.is_terminal() {
                    break;
                }
                let can_step = probe.state.current_actor() == Some(observer)
                    || matches!(probe.state.waiting, WaitingV2::ChooseActive { .. });
                if !can_step {
                    break;
                }
                let bits = probe.legal_action_bits(reg);
                if bits.count_ones() != 1 {
                    break;
                }
                let only = bits.trailing_zeros() as usize;
                if let Some(a) = Action::from_index(only, probe.state.waiting.is_choose_active()) {
                    probe.step_rl(reg, a);
                } else {
                    break;
                }
            }
            if probe.state.is_terminal() && probe.state.winner == observer {
                let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
                top_candidates[0] = SearchCandidate {
                    action_idx: idx,
                    visits: 0,
                    q: 1.0,
                    prior: 1.0,
                    ..SearchCandidate::default()
                };
                return SearchDecision {
                    action_idx: idx,
                    root_v_pub: 1.0,
                    best_q: 1.0,
                    sims_used: 0,
                    unique_evals: 0,
                    used_lethal: true,
                    top_candidates,
                    top_len: 1,
                };
            }
        }
    }

    // Pass 3: deterministic multi-ply fast-action lethal DFS (zero-RNG, zero-draw, observer-only).
    if let Some(lethal_idx) = fast_action_lethal_dfs(
        reg,
        game,
        observer,
        4,
        128,
        Instant::now() + Duration::from_millis(4),
    ) {
        let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
        top_candidates[0] = SearchCandidate {
            action_idx: lethal_idx,
            visits: 0,
            q: 1.0,
            prior: 1.0,
            ..SearchCandidate::default()
        };
        return SearchDecision {
            action_idx: lethal_idx,
            root_v_pub: 1.0,
            best_q: 1.0,
            sims_used: 0,
            unique_evals: 0,
            used_lethal: true,
            top_candidates,
            top_len: 1,
        };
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
    tree.expand_node(0, observer, &root_lp, root_bits, root_v_pub);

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
    if matches!(game.state.waiting, WaitingV2::RerollDice { .. }) {
        dedup_reroll_candidates(
            reg,
            game,
            observer,
            &mut root_lp,
            &mut tree,
            &mut candidates,
        );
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
            return SearchDecision {
                action_idx: only_a,
                root_v_pub,
                best_q: root_v_pub,
                sims_used: 0,
                unique_evals: eval_cache.len(),
                used_lethal: false,
                top_candidates,
                top_len: 1,
            };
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
    let m_init = candidates.len().min(cfg.max_considered_actions.max(2));
    candidates.truncate(m_init);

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
        (best_a, pm)
    };

    let num_phases = (candidates.len() as f32).log2().ceil().max(1.0) as usize;
    let sims_per_phase_budget = (total_budget / num_phases).max(candidates.len());

    struct PendingLeaf {
        leaf_node: Option<usize>,
        leaf_actor: u8,
        path: Vec<(usize, usize)>,
        bits: u128,
        batch_slot: usize,
    }

    struct ToEncode {
        leaf_node: Option<usize>,
        leaf_state: GameV2,
        leaf_actor: u8,
        path: Vec<(usize, usize)>,
    }

    struct EncodedLeaf {
        obs: [f32; ACTOR_OBS_DIM],
        tok: [i32; NUM_ENTITY_TOKENS],
        eq: [i32; CHAR_EQUIP_SLOTS],
        mask: [f32; ACTION_SPACE_SIZE],
        bits: u128,
        hash: u64,
    }

    let mut tasks: Vec<(usize, u32)> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut to_encode: Vec<ToEncode> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut pending: Vec<PendingLeaf> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_hashes: Vec<u64> = Vec::with_capacity(MAX_WAVE_LEAVES);
    let mut batch_obs = Vec::with_capacity(MAX_WAVE_LEAVES * ACTOR_OBS_DIM);
    let mut batch_tok = Vec::with_capacity(MAX_WAVE_LEAVES * NUM_ENTITY_TOKENS);
    let mut batch_eq = Vec::with_capacity(MAX_WAVE_LEAVES * CHAR_EQUIP_SLOTS);
    let mut batch_mask = Vec::with_capacity(MAX_WAVE_LEAVES * ACTION_SPACE_SIZE);
    let mut path_scratch: Vec<(usize, usize)> = Vec::with_capacity(24);
    let mut sims_used = 0usize;

    // 4. Parallel-prepared waves across Sequential Halving phases with inner-wave deadline checks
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

            // Stage 1: build task seeds & sample determinizations (rayon-parallel for >= 16 leaves)
            tasks.clear();
            for &(_act_idx, root_ei) in &candidates {
                for _ in 0..reps {
                    tasks.push((root_ei, rng.next_u32().max(1)));
                }
            }
            let dets: Vec<(usize, GameV2)> = if tasks.len() >= 16 {
                tasks
                    .par_iter()
                    .map(|&(root_ei, task_seed)| {
                        let mut local_rng = MinStdRng::new(task_seed);
                        let det = sample_belief_determinization(
                            reg,
                            game,
                            observer,
                            &root_belief,
                            &mut local_rng,
                        );
                        (root_ei, det)
                    })
                    .collect()
            } else {
                tasks
                    .iter()
                    .map(|&(root_ei, task_seed)| {
                        let mut local_rng = MinStdRng::new(task_seed);
                        let det = sample_belief_determinization(
                            reg,
                            game,
                            observer,
                            &root_belief,
                            &mut local_rng,
                        );
                        (root_ei, det)
                    })
                    .collect()
            };

            // Stage 2: sequential tree descent with inner-wave deadline check
            to_encode.clear();
            for (root_ei, det) in dets {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    break;
                }
                sims_used += 1;
                let (leaf_node, leaf_state, leaf_actor, term_opt) =
                    tree.descend_from_root_edge(reg, det, root_ei, cfg.c_puct, &mut path_scratch);
                if let Some(tval) = term_opt {
                    tree.backup(&path_scratch, leaf_actor, tval);
                    continue;
                }
                tree.apply_virtual_loss(&path_scratch);
                to_encode.push(ToEncode {
                    leaf_node,
                    leaf_state,
                    leaf_actor,
                    path: path_scratch.clone(),
                });
            }

            if to_encode.is_empty() {
                continue;
            }

            // Stage 3: encode & hash non-terminal leaves (rayon-parallel for >= 16 leaves)
            let encode_one = |item: &ToEncode| -> EncodedLeaf {
                let mut obs = [0.0f32; ACTOR_OBS_DIM];
                let mut tok = [0i32; NUM_ENTITY_TOKENS];
                let mut eq = [0i32; CHAR_EQUIP_SLOTS];
                let mut mask = [0.0f32; ACTION_SPACE_SIZE];
                let bits = encode_actor_f32_mask(
                    reg,
                    &item.leaf_state,
                    &mut obs,
                    &mut tok,
                    &mut eq,
                    &mut mask,
                );
                let hash = hash_public_obs(&obs, &tok, &eq, bits);
                EncodedLeaf {
                    obs,
                    tok,
                    eq,
                    mask,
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
            pending.clear();
            batch_hashes.clear();
            batch_obs.clear();
            batch_tok.clear();
            batch_eq.clear();
            batch_mask.clear();
            for (item, enc) in to_encode.drain(..).zip(encoded) {
                if let Some((cached_lp, cached_val)) = eval_cache.get(&enc.hash) {
                    if let Some(ln) = item.leaf_node {
                        tree.expand_node(ln, item.leaf_actor, cached_lp, enc.bits, *cached_val);
                    }
                    tree.revert_virtual_loss(&item.path);
                    tree.backup(&item.path, item.leaf_actor, *cached_val);
                    continue;
                }
                let batch_slot =
                    if let Some(existing) = batch_hashes.iter().position(|&eh| eh == enc.hash) {
                        existing
                    } else {
                        let slot = batch_hashes.len();
                        batch_hashes.push(enc.hash);
                        batch_obs.extend_from_slice(&enc.obs);
                        batch_tok.extend_from_slice(&enc.tok);
                        batch_eq.extend_from_slice(&enc.eq);
                        batch_mask.extend_from_slice(&enc.mask);
                        slot
                    };
                pending.push(PendingLeaf {
                    leaf_node: item.leaf_node,
                    leaf_actor: item.leaf_actor,
                    path: item.path,
                    bits: enc.bits,
                    batch_slot,
                });
            }

            if batch_hashes.is_empty() {
                continue;
            }
            let bsz = batch_hashes.len();
            // Stage 5: GPU-only fixed batch bucketing (16 / 32 / 64) to avoid kernel recompiles.
            let padded_bsz = if cfg!(any(feature = "metal", feature = "cuda", feature = "wgpu")) {
                if bsz <= 16 {
                    16
                } else if bsz <= 32 {
                    32
                } else if bsz <= 64 {
                    64
                } else {
                    bsz
                }
            } else {
                bsz
            };
            if padded_bsz > bsz {
                let last_obs = batch_obs[(bsz - 1) * ACTOR_OBS_DIM..bsz * ACTOR_OBS_DIM].to_vec();
                let last_tok =
                    batch_tok[(bsz - 1) * NUM_ENTITY_TOKENS..bsz * NUM_ENTITY_TOKENS].to_vec();
                let last_eq =
                    batch_eq[(bsz - 1) * CHAR_EQUIP_SLOTS..bsz * CHAR_EQUIP_SLOTS].to_vec();
                let last_mask =
                    batch_mask[(bsz - 1) * ACTION_SPACE_SIZE..bsz * ACTION_SPACE_SIZE].to_vec();
                for _ in bsz..padded_bsz {
                    batch_obs.extend_from_slice(&last_obs);
                    batch_tok.extend_from_slice(&last_tok);
                    batch_eq.extend_from_slice(&last_eq);
                    batch_mask.extend_from_slice(&last_mask);
                }
            }

            let obs_t = Tensor::<1>::from_data(batch_obs.as_slice(), device)
                .reshape([padded_bsz, ACTOR_OBS_DIM]);
            let tok_t = Tensor::<1, Int>::from_data(batch_tok.as_slice(), device)
                .reshape([padded_bsz, NUM_ENTITY_TOKENS]);
            let eq_t = Tensor::<1, Int>::from_data(batch_eq.as_slice(), device)
                .reshape([padded_bsz, CHAR_EQUIP_SLOTS]);
            let msk_t = Tensor::<1>::from_data(batch_mask.as_slice(), device)
                .reshape([padded_bsz, ACTION_SPACE_SIZE]);

            // Zero-covariate-shift `V_pub` evaluation!
            let (lp_t, val_t) = net.forward_search(obs_t, tok_t, eq_t, msk_t);
            let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1)], 1);
            let packed_vec: Vec<f32> = packed.into_data().try_to_vec().unwrap();
            let stride = ACTION_SPACE_SIZE + 1;

            // Stage 6: cache & backpropagate only real entries `0..bsz`
            for (bi, &h) in batch_hashes.iter().enumerate() {
                let row = &packed_vec[bi * stride..(bi + 1) * stride];
                let mut lp_arr = [0.0f32; ACTION_SPACE_SIZE];
                lp_arr.copy_from_slice(&row[..ACTION_SPACE_SIZE]);
                let v_clamped = if row[ACTION_SPACE_SIZE].is_finite() {
                    row[ACTION_SPACE_SIZE].clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                eval_cache.insert(h, (lp_arr, v_clamped));
            }

            for p in &pending {
                let row = &packed_vec[p.batch_slot * stride..(p.batch_slot + 1) * stride];
                let lrow = &row[..ACTION_SPACE_SIZE];
                let val = if row[ACTION_SPACE_SIZE].is_finite() {
                    row[ACTION_SPACE_SIZE].clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                if let Some(ln) = p.leaf_node {
                    tree.expand_node(ln, p.leaf_actor, lrow, p.bits, val);
                }
                tree.revert_virtual_loss(&p.path);
                tree.backup(&p.path, p.leaf_actor, val);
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
            let s1 = halving_score(rel1, q1, e1.visits, max_visits);
            let s2 = halving_score(rel2, q2, e2.visits, max_visits);
            s2.total_cmp(&s1)
        });
        let keep = m_cur.div_ceil(2).max(1);
        candidates.truncate(keep);

        // Live-deadline early stopping when top-1 decisively leads top-2.
        if deadline.is_some() && candidates.len() >= 2 {
            let (a0, ei0) = candidates[0];
            let (_a1, ei1) = candidates[1];
            let e0 = &tree.edges[ei0];
            let e1 = &tree.edges[ei1];
            if e0.visits >= 32 && e1.visits >= 16 {
                let q0 = e0.value_sum / (e0.visits as f32);
                let q1 = e1.value_sum / (e1.visits as f32);
                let q_gap = q0 - q1;
                if q_gap > 0.40 || (q_gap > 0.25 && p_max > 0.95 && a0 == top_prior_action) {
                    break;
                }
            }
        }
    }

    // Final selection: among well-visited finalists (`visits >= 64 && visits >= max_visits / 2`),
    // pick strictly by empirical `Q + 1e-4 * clamp(rel_lp, -4, 0)` so priors never override Q.
    let (action_idx, best_q) = {
        let mut root_max_v = 0u32;
        let mut root_max_lp = f32::NEG_INFINITY;
        let mut ei = tree.nodes[0].first_edge;
        while ei >= 0 {
            let e = &tree.edges[ei as usize];
            if e.visits > root_max_v {
                root_max_v = e.visits;
            }
            let a = e.action_idx as usize;
            if root_lp[a].is_finite() && root_lp[a] > root_max_lp {
                root_max_lp = root_lp[a];
            }
            ei = e.next_edge;
        }
        let min_finalist_visits = (root_max_v / 2).max(64);
        let mut best_finalist: Option<(usize, f32, f32)> = None;
        if root_max_v >= 64 {
            let mut ei = tree.nodes[0].first_edge;
            while ei >= 0 {
                let e = &tree.edges[ei as usize];
                if e.visits >= min_finalist_visits {
                    let a = e.action_idx as usize;
                    let q = (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0);
                    let rel = if root_lp[a].is_finite() && root_max_lp.is_finite() {
                        (root_lp[a] - root_max_lp).clamp(-4.0, 0.0)
                    } else {
                        -4.0
                    };
                    let score = q + 1e-4 * rel;
                    if best_finalist.is_none_or(|(_, _, bs)| score > bs) {
                        best_finalist = Some((a, q, score));
                    }
                }
                ei = e.next_edge;
            }
        }
        if let Some((a, q, _)) = best_finalist {
            (a, q)
        } else {
            candidates
                .first()
                .map(|&(a, ei)| {
                    let e = &tree.edges[ei];
                    let q = if e.visits > 0 {
                        (e.value_sum / (e.visits as f32)).clamp(-1.0, 1.0)
                    } else {
                        root_v_pub
                    };
                    (a, q)
                })
                .unwrap_or((first_legal, root_v_pub))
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
    });
    let mut top_candidates = [SearchCandidate::default(); MAX_REPORTED_CANDIDATES];
    let top_len = all_root.len().min(MAX_REPORTED_CANDIDATES);
    top_candidates[..top_len].copy_from_slice(&all_root[..top_len]);

    SearchDecision {
        action_idx,
        root_v_pub,
        best_q,
        sims_used,
        unique_evals: eval_cache.len(),
        used_lethal: false,
        top_candidates,
        top_len,
    }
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
        let mut tree = SoTree::new(0, 4);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, &lp, 0b111, 0.0);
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
        tree.expand_node(0, root_actor, &lp, root_bits, 0.0);
        let root_ei = tree.find_root_edge(first_act).expect("root edge exists");

        // Advance one step to find the actual next actor, then poison child node with opposite actor.
        let mut probe = game;
        if let Some(a) = Action::from_index(first_act, probe.state.waiting.is_choose_active()) {
            probe.step_rl(reg, a);
        }
        advance_forced_1_action(reg, &mut probe);
        let expected_next_actor = probe.state.current_actor().unwrap_or(0);
        let wrong_actor = expected_next_actor ^ 1;
        tree.nodes.push(SoNode::new(wrong_actor));
        tree.edges[root_ei].child = 1;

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
        let mut tree = SoTree::new(0, 4);
        let lp = [0.0f32; ACTION_SPACE_SIZE];
        tree.expand_node(0, 0, &lp, 0b0011, 0.2);
        let e0 = tree.find_root_edge(0).expect("edge 0 exists");
        tree.edges[e0].visits = 7;
        tree.edges[e0].value_sum = 3.5;

        // Expand with newly legal action bit 2
        tree.expand_node(0, 0, &lp, 0b0111, 0.2);
        let e0_after = tree.find_root_edge(0).expect("edge 0 still exists");
        let e2 = tree.find_root_edge(2).expect("edge 2 dynamically added");
        assert_eq!(e0_after, e0);
        assert_eq!(tree.edges[e0_after].visits, 7);
        assert_eq!(tree.edges[e2].visits, 0);
        assert_eq!(tree.nodes[0].seen_bits, 0b0111);
    }

    #[test]
    fn search_decision_reports_ordered_top_candidates() {
        use crate::model::RetaimNetConfig;

        let reg = &REGISTRY_V2;
        let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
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
        let device = Device::default();
        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let cfg = BeliefSearchConfig {
            num_worlds: 2,
            sims_per_world: 4,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_detailed(&REGISTRY_V2, &game, &net, &device, cfg, 11, None);
        assert!(dec.top_len >= 1);
        assert!(dec.top_len <= MAX_REPORTED_CANDIDATES);
        assert_eq!(dec.top_candidates[0].action_idx, dec.action_idx);
        for c in &dec.top_candidates[..dec.top_len] {
            assert!(c.action_idx < ACTION_SPACE_SIZE);
            assert!(c.q.is_finite());
            assert!(c.prior.is_finite());
            assert!((c.pv_len as usize) <= MAX_PV_LEN);
            for &pa in &c.pv_actions[..c.pv_len as usize] {
                assert!((pa as usize) < ACTION_SPACE_SIZE);
            }
        }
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
        game.state.players[1].dice = DicePoolV2::EMPTY;
        let det_roll = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
        assert_eq!(det_roll.state.players[1].dice.total(), 8);

        game.state.phase = PhaseKind::Action;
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

        // Attached card 500 must stay pinned in place with its original def_idx.
        assert_eq!(det.state.players[opp].hands.as_slice()[0].uid, Uid(500));
        assert_eq!(det.state.players[opp].hands.as_slice()[0].def_idx, fallback);
        // Unattached placeholders must be synthesized into diverse cards.
        let unattached_defs: HashSet<DefIdx> = det.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .skip(1)
            .chain(det.state.players[opp].pile.as_slice().iter())
            .map(|c| c.def_idx)
            .collect();
        assert!(
            unattached_defs.len() > 1,
            "expected unattached placeholders to be synthesized even when one card has attachment, got {:?}",
            unattached_defs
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
        root_lp[90] = -1.0; // keep all
        root_lp[91] = -2.0; // keep active (Geo) -> identical keep pool (none rerolled)
        root_lp[92] = -3.0; // keep team (Geo) -> identical keep pool
        let mut bits = 0u128;
        bits |= (1u128 << 90) | (1u128 << 91) | (1u128 << 92);

        let mut tree = SoTree::new(0, 4);
        tree.expand_node(0, 0, &root_lp, bits, 0.0);
        let p_before: f32 = (90..=92)
            .map(|a| tree.edges[tree.find_root_edge(a).unwrap()].prior)
            .sum();

        let mut candidates = vec![
            (90, tree.find_root_edge(90).unwrap()),
            (91, tree.find_root_edge(91).unwrap()),
            (92, tree.find_root_edge(92).unwrap()),
        ];
        dedup_reroll_candidates(reg, &game, 0, &mut root_lp, &mut tree, &mut candidates);
        assert_eq!(candidates.len(), 1);
        let (kept_a, kept_ei) = candidates[0];
        assert_eq!(kept_a, 90);
        assert!((tree.edges[kept_ei].prior - p_before).abs() < 1e-5);
        assert!(root_lp[kept_a] > -1.0);
    }

    #[test]
    fn fast_action_lethal_dfs_finds_multi_ply_tuning_then_skill_kill() {
        use crate::model::RetaimNetConfig;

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
        // Set up Action phase for player 0: opponent has only 1 active alive char at 1 HP.
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].characters[0].hp = 1;
        game.state.players[1].characters[1].hp = 0;
        game.state.players[1].characters[1].alive = false;
        game.state.players[1].characters[2].hp = 0;
        game.state.players[1].characters[2].alive = false;

        // Give player 0 only 3 wrong-element dice (Pyro) so they must tune 1 card into Cryo
        // before casting Ganyu's (1101) Normal Attack (1 Cryo + 2 Void = 3 dice) for lethal.
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::Pyro, 3);
        assert!(!game.state.players[0].hands.is_empty());

        // Make sure no 1-ply direct lethal skill is legal right now.
        let bits = game.legal_action_bits(reg);
        assert_eq!((bits >> 3) & 1, 0, "Normal attack should need 1 Cryo die");
        assert_ne!(
            (bits >> 47) & 1,
            0,
            "Elemental tuning hand card 0 should be legal"
        );

        let device = Device::default();
        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let cfg = BeliefSearchConfig {
            num_worlds: 2,
            sims_per_world: 2,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_detailed(&REGISTRY_V2, &game, &net, &device, cfg, 11, None);
        assert!(dec.used_lethal, "expected DFS to find tune -> kill lethal");
        assert!(
            (47..57).contains(&dec.action_idx),
            "expected tuning action (47..57), got {}",
            dec.action_idx
        );
    }
}
