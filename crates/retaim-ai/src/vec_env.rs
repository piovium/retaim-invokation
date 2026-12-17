// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-FFI pure-Rust Rayon parallelized `RustBatchEnv` feeding flat contiguous buffers
// directly into Burn GPU/CPU tensors.

use rayon::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use retaim_core::cards::{CORE_REGISTRY, META_DECKS};
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_observation};
use retaim_core::engine::{legal_actions, new_game, step};
use retaim_core::search::search_best_action;
use retaim_core::state::{GameConfig, GameState, WaitingFor};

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

struct EnvSlot {
    state: GameState,
    seed_counter: u32,
    matchup_idx: usize,
    prev_hp_diff: [i16; 2],
}

impl EnvSlot {
    fn new(seed: u32, matchup_idx: usize) -> Self {
        let state = spawn_match(seed, matchup_idx);
        let prev_hp_diff = calc_hp_diff(&state);
        Self {
            state,
            seed_counter: seed,
            matchup_idx,
            prev_hp_diff,
        }
    }

    fn reset(&mut self) {
        self.seed_counter = self.seed_counter.wrapping_add(7919);
        self.matchup_idx = self.matchup_idx.wrapping_add(1);
        self.state = spawn_match(self.seed_counter, self.matchup_idx);
        self.prev_hp_diff = calc_hp_diff(&self.state);
    }
}

#[inline]
fn spawn_match(seed: u32, matchup_idx: usize) -> GameState {
    let n = META_DECKS.len();
    let d0 = &META_DECKS[matchup_idx % n];
    let d1 = &META_DECKS[(matchup_idx / n) % n];
    new_game(CORE_REGISTRY, d0, d1, seed, GameConfig::default())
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
}

impl RustBatchEnv {
    pub fn new(num_envs: usize, seed: u32, hp_shaping: f32) -> Self {
        let envs = (0..num_envs)
            .map(|i| EnvSlot::new(seed.wrapping_add((i as u32) * 1009 + 1), i))
            .collect();
        Self { envs, hp_shaping }
    }

    #[allow(dead_code)]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    pub fn reset_all(&mut self) -> StepBatchOut {
        let n = self.envs.len();
        let mut actor_obs = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut token_ids = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut critic_priv = vec![0.0f32; n * PRIVILEGED_DIM];
        let mut action_mask_f32 = vec![0.0f32; n * ACTION_SPACE_SIZE];
        let mut next_actors = vec![0u8; n];

        self.envs
            .par_iter_mut()
            .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(next_actors.par_iter_mut())
            .for_each(|(((((slot, a_out), t_out), c_out), m_out), actor_out)| {
                slot.reset();
                *actor_out = slot.state.current_actor().unwrap_or(0);
                let mut bool_mask = [false; ACTION_SPACE_SIZE];
                encode_observation(
                    CORE_REGISTRY,
                    &slot.state,
                    a_out.try_into().unwrap(),
                    t_out.try_into().unwrap(),
                    c_out.try_into().unwrap(),
                    &mut bool_mask,
                );
                for (dst, &ok) in m_out.iter_mut().zip(bool_mask.iter()) {
                    *dst = if ok { 1.0 } else { 0.0 };
                }
            });

        StepBatchOut {
            actor_obs,
            token_ids,
            critic_priv,
            action_mask_f32,
            next_actors,
            rewards: vec![0.0; n],
            dones: vec![false; n],
            winners: vec![255; n],
        }
    }

    pub fn step_batch(&mut self, actions: &[usize]) -> StepBatchOut {
        let n = self.envs.len();
        debug_assert_eq!(actions.len(), n);

        let mut actor_obs = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut token_ids = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut critic_priv = vec![0.0f32; n * PRIVILEGED_DIM];
        let mut action_mask_f32 = vec![0.0f32; n * ACTION_SPACE_SIZE];
        let mut next_actors = vec![0u8; n];
        let mut rewards = vec![0.0f32; n];
        let mut dones = vec![false; n];
        let mut winners = vec![255u8; n];
        let shaping = self.hp_shaping;

        self.envs
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(next_actors.par_iter_mut())
            .zip(rewards.par_iter_mut())
            .zip(dones.par_iter_mut())
            .zip(winners.par_iter_mut())
            .for_each(
                |(
                    ((((((((slot, &act_idx), a_out), t_out), c_out), m_out), n_act), rew), done),
                    win_out,
                )| {
                    let actor = slot.state.current_actor().unwrap_or(0);
                    let is_choose = matches!(
                        slot.state.waiting,
                        WaitingFor::InitActive { .. } | WaitingFor::DefeatedSwitch { .. }
                    );
                    let action = Action::from_index(act_idx, is_choose).unwrap_or_else(|| {
                        let mut buf = ActionBuf::new();
                        legal_actions(CORE_REGISTRY, &slot.state, &mut buf);
                        buf.as_slice()
                            .first()
                            .copied()
                            .unwrap_or(Action::DeclareEnd)
                    });

                    let outcome = step(CORE_REGISTRY, &mut slot.state, action);
                    let new_hp_diff = calc_hp_diff(&slot.state);
                    let delta_hp =
                        f32::from(new_hp_diff[actor as usize] - slot.prev_hp_diff[actor as usize]);
                    slot.prev_hp_diff = new_hp_diff;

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
                        slot.reset();
                    } else {
                        *done = false;
                        *win_out = 255;
                        *rew = shaping * delta_hp;
                    }

                    *n_act = slot.state.current_actor().unwrap_or(0);
                    let mut bool_mask = [false; ACTION_SPACE_SIZE];
                    encode_observation(
                        CORE_REGISTRY,
                        &slot.state,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        &mut bool_mask,
                    );
                    for (dst, &ok) in m_out.iter_mut().zip(bool_mask.iter()) {
                        *dst = if ok { 1.0 } else { 0.0 };
                    }
                },
            );

        StepBatchOut {
            actor_obs,
            token_ids,
            critic_priv,
            action_mask_f32,
            next_actors,
            rewards,
            dones,
            winners,
        }
    }

    pub fn search_actions_batch(&self, depth: u8) -> Vec<usize> {
        self.envs
            .par_iter()
            .map(|slot| {
                let (act, _) = search_best_action(CORE_REGISTRY, &slot.state, depth);
                act.to_index().unwrap_or(57)
            })
            .collect()
    }
}
