// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation-per-step pure-Rust Rayon `RustBatchEnv` writing in-place into pre-allocated
// flat buffers fed directly into Burn GPU/CPU tensors.
// - Reuses cached `u128` legal masks (eliminating double `legal_action_mask` calls per step).
// - Auto-advances forced 1-action states (0-entropy / 0-gradient steps) to cut wasted NN evals ~20%.

use rayon::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::cards::CORE_REGISTRY;
use retaim_core::deck_pool::{DeckPool, VERIFIED_CHAR_IDS, generate_synergy_deck};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_observation_f32_mask,
};
use retaim_core::engine::{legal_action_bits, new_game_from_ids, step};
use retaim_core::rng::MinStdRng;
use retaim_core::search::search_best_action;
use retaim_core::state::{GameConfig, GameState};

pub struct StepBatchOut {
    pub actor_obs: Vec<f32>,
    pub token_ids: Vec<i32>,
    pub critic_priv: Vec<f32>,
    pub action_mask_f32: Vec<f32>,
    pub next_actors: Vec<u8>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub winners: Vec<u8>,
}

impl StepBatchOut {
    pub fn new(num_envs: usize) -> Self {
        Self {
            actor_obs: vec![0.0; num_envs * ACTOR_OBS_DIM],
            token_ids: vec![0; num_envs * NUM_ENTITY_TOKENS],
            critic_priv: vec![0.0; num_envs * PRIVILEGED_DIM],
            action_mask_f32: vec![0.0; num_envs * ACTION_SPACE_SIZE],
            next_actors: vec![0; num_envs],
            rewards: vec![0.0; num_envs],
            dones: vec![false; num_envs],
            winners: vec![255; num_envs],
        }
    }
}

struct EnvSlot {
    state: GameState,
    seed_counter: u32,
    matchup_idx: usize,
    prev_hp_diff: [i16; 2],
    legal_bits: u128,
}

impl EnvSlot {
    fn new(seed: u32, matchup_idx: usize, pool: &DeckPool, mix_random: f32) -> Self {
        let mut state = spawn_match(seed, matchup_idx, pool, mix_random);
        let legal_bits = advance_forced_states(&mut state);
        let prev_hp_diff = calc_hp_diff(&state);
        Self {
            state,
            seed_counter: seed,
            matchup_idx,
            prev_hp_diff,
            legal_bits,
        }
    }

    fn reset(&mut self, pool: &DeckPool, mix_random: f32) {
        self.seed_counter = self.seed_counter.wrapping_add(7919);
        self.matchup_idx = self.matchup_idx.wrapping_add(1);
        self.state = spawn_match(self.seed_counter, self.matchup_idx, pool, mix_random);
        self.legal_bits = advance_forced_states(&mut self.state);
        self.prev_hp_diff = calc_hp_diff(&self.state);
    }
}

/// Auto-step any forced 1-action states (e.g., 1 alive standby on DefeatedSwitch or 0-dice DeclareEnd)
/// where a policy has zero entropy and zero gradient, returning the `u128` legal mask of the first
/// non-trivial decision state (or 0 if terminal).
#[inline]
fn advance_forced_states(state: &mut GameState) -> u128 {
    for _ in 0..16 {
        if state.is_terminal() {
            return 0;
        }
        let bits = legal_action_bits(CORE_REGISTRY, state);
        if bits.count_ones() != 1 {
            return bits;
        }
        let only_idx = bits.trailing_zeros() as usize;
        if let Some(act) = Action::from_index(only_idx, state.waiting.is_choose_active()) {
            step(CORE_REGISTRY, state, act);
        } else {
            return bits;
        }
    }
    if state.is_terminal() {
        0
    } else {
        legal_action_bits(CORE_REGISTRY, state)
    }
}

#[inline]
fn spawn_match(seed: u32, matchup_idx: usize, pool: &DeckPool, mix_random: f32) -> GameState {
    let mut rng = MinStdRng::new(
        seed.wrapping_mul(1_664_525)
            .wrapping_add((matchup_idx as u32).wrapping_mul(1_013_904_223))
            .max(1),
    );
    let use_rand = |r: &mut MinStdRng| -> bool {
        mix_random > 0.0 && (r.next_u32() as f32 / 2_147_483_647.0) < mix_random
    };
    let (c0, k0) = if use_rand(&mut rng) {
        let d = generate_synergy_deck(CORE_REGISTRY, VERIFIED_CHAR_IDS, &mut rng);
        (d.characters, d.cards)
    } else {
        let d = pool.sample(&mut rng);
        (d.characters, d.cards)
    };
    let (c1, k1) = if use_rand(&mut rng) {
        let d = generate_synergy_deck(CORE_REGISTRY, VERIFIED_CHAR_IDS, &mut rng);
        (d.characters, d.cards)
    } else {
        let d = pool.sample(&mut rng);
        (d.characters, d.cards)
    };
    new_game_from_ids(
        CORE_REGISTRY,
        &c0,
        &k0,
        &c1,
        &k1,
        seed,
        GameConfig::default(),
    )
}

#[inline]
fn calc_hp_diff(state: &GameState) -> [i16; 2] {
    let hp0: i16 = state.players[0]
        .characters
        .iter()
        .map(|c| i16::from(c.hp.max(0)))
        .sum();
    let hp1: i16 = state.players[1]
        .characters
        .iter()
        .map(|c| i16::from(c.hp.max(0)))
        .sum();
    [hp0 - hp1, hp1 - hp0]
}

pub struct RustBatchEnv {
    envs: Vec<EnvSlot>,
    hp_shaping: f32,
    deck_pool: DeckPool,
    mix_random: f32,
}

impl RustBatchEnv {
    #[cfg(test)]
    pub fn new(num_envs: usize, seed: u32, hp_shaping: f32) -> Self {
        Self::with_decks(num_envs, seed, hp_shaping, DeckPool::builtin_v73(), 0.0)
    }

    pub fn with_decks(
        num_envs: usize,
        seed: u32,
        hp_shaping: f32,
        deck_pool: DeckPool,
        mix_random: f32,
    ) -> Self {
        let mix = mix_random.clamp(0.0, 1.0);
        let envs = (0..num_envs)
            .map(|i| {
                EnvSlot::new(
                    seed.wrapping_add((i as u32).wrapping_mul(1009).wrapping_add(1)),
                    i,
                    &deck_pool,
                    mix,
                )
            })
            .collect();
        Self {
            envs,
            hp_shaping,
            deck_pool,
            mix_random: mix,
        }
    }

    #[inline]
    pub fn set_hp_shaping(&mut self, hp_shaping: f32) {
        self.hp_shaping = hp_shaping;
    }

    /// Reset a sub-range of environments in-place.
    pub fn reset_range_into(&mut self, range: std::ops::Range<usize>, out: &mut StepBatchOut) {
        debug_assert_eq!(range.len(), out.next_actors.len());
        out.rewards.fill(0.0);
        out.dones.fill(false);
        out.winners.fill(255);
        let pool = &self.deck_pool;
        let mix = self.mix_random;

        self.envs[range]
            .par_iter_mut()
            .zip(out.actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(out.critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(out.next_actors.par_iter_mut())
            .for_each(|(((((slot, a_out), t_out), c_out), m_out), actor_out)| {
                slot.reset(pool, mix);
                *actor_out = slot.state.current_actor().unwrap_or(0);
                slot.legal_bits = encode_observation_f32_mask(
                    CORE_REGISTRY,
                    &slot.state,
                    a_out.try_into().unwrap(),
                    t_out.try_into().unwrap(),
                    c_out.try_into().unwrap(),
                    m_out.try_into().unwrap(),
                );
            });
    }

    /// Reset all environments in-place into a pre-allocated `StepBatchOut` (zero heap allocation).
    pub fn reset_all_into(&mut self, out: &mut StepBatchOut) {
        self.reset_range_into(0..self.envs.len(), out);
    }

    /// Step a sub-range of environments in parallel in-place.
    pub fn step_range_into(
        &mut self,
        range: std::ops::Range<usize>,
        actions: &[usize],
        out: &mut StepBatchOut,
    ) {
        debug_assert_eq!(actions.len(), range.len());
        debug_assert_eq!(out.next_actors.len(), range.len());
        let shaping = self.hp_shaping;
        let pool = &self.deck_pool;
        let mix = self.mix_random;

        self.envs[range]
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(out.actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(out.critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(out.next_actors.par_iter_mut())
            .zip(out.rewards.par_iter_mut())
            .zip(out.dones.par_iter_mut())
            .zip(out.winners.par_iter_mut())
            .for_each(
                |(
                    ((((((((slot, &act_idx), a_out), t_out), c_out), m_out), n_act), rew), done),
                    win_out,
                )| {
                    let actor = slot.state.current_actor().unwrap_or(0);
                    let is_choose = slot.state.waiting.is_choose_active();
                    // O(1) legality check against cached `slot.legal_bits` (eliminates duplicate legal_action_mask!)
                    let valid_idx =
                        if act_idx < ACTION_SPACE_SIZE && ((slot.legal_bits >> act_idx) & 1) != 0 {
                            act_idx
                        } else if slot.legal_bits != 0 {
                            slot.legal_bits.trailing_zeros() as usize
                        } else {
                            57
                        };
                    let action =
                        Action::from_index(valid_idx, is_choose).unwrap_or(Action::DeclareEnd);

                    let mut outcome = step(CORE_REGISTRY, &mut slot.state, action);
                    if !outcome.terminal {
                        let _ = advance_forced_states(&mut slot.state);
                        if slot.state.is_terminal() {
                            outcome.terminal = true;
                            outcome.winner = slot.state.winner;
                        }
                    }

                    if outcome.terminal {
                        *done = true;
                        *win_out = outcome.winner;
                        *rew = if outcome.winner == actor {
                            1.0
                        } else if outcome.winner == (actor ^ 1) {
                            -1.0
                        } else {
                            0.0
                        };
                        slot.reset(pool, mix);
                    } else {
                        let new_hp_diff = calc_hp_diff(&slot.state);
                        let delta_hp = f32::from(
                            new_hp_diff[actor as usize] - slot.prev_hp_diff[actor as usize],
                        );
                        slot.prev_hp_diff = new_hp_diff;
                        *done = false;
                        *win_out = 255;
                        *rew = shaping * delta_hp;
                    }

                    *n_act = slot.state.current_actor().unwrap_or(0);
                    slot.legal_bits = encode_observation_f32_mask(
                        CORE_REGISTRY,
                        &slot.state,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                },
            );
    }

    /// Step all environments in parallel in-place into `out` (zero heap allocations per step).
    pub fn step_batch_into(&mut self, actions: &[usize], out: &mut StepBatchOut) {
        self.step_range_into(0..self.envs.len(), actions, out);
    }

    /// Run Alpha-Beta search only on active environments where `run_mask[i]` is true.
    pub fn search_actions_masked(&self, depth: u8, run_mask: &[bool]) -> Vec<usize> {
        self.envs
            .par_iter()
            .zip(run_mask.par_iter())
            .map(|(slot, &active)| {
                if !active {
                    return 57;
                }
                let (act, _) = search_best_action(CORE_REGISTRY, &slot.state, depth);
                act.to_index().unwrap_or(57)
            })
            .collect()
    }
}
