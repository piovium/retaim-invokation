// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// PyO3 + Rayon high-throughput batched vectorized environment (`BatchEnv`)
// and live `genius-invokation` server Protobuf encoder/decoder bridge.
// Works seamlessly on Apple Silicon (M4 Mac) and Linux x86_64 (GCP).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

use retaim_core::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use retaim_core::cards::{CORE_REGISTRY, META_DECKS};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOKEN_FEAT_DIM,
    encode_observation,
};
use retaim_core::engine::{legal_actions, new_game, step};
use retaim_core::generated_catalog::FULL_CATALOG;
use retaim_core::search::search_best_action;
use retaim_core::state::{GameConfig, GameState, WaitingFor};

use retaim_proto::bridge::{
    choose_heuristic_response, decode_notification_b64, decode_request_b64, encode_pb_state,
    encode_response_b64, pb_action_to_rl_index,
};
use retaim_proto::pb;

struct EnvSlot {
    state: GameState,
    seed_counter: u32,
    matchup_idx: usize,
    /// Step-level HP delta shaping tracker (optional dense reward support).
    prev_hp_diff: [i16; 2],
}

impl EnvSlot {
    fn new(seed: u32, matchup_idx: usize) -> Self {
        let state = spawn_match(seed, matchup_idx);
        let hp_diff = calc_hp_diff(&state);
        Self {
            state,
            seed_counter: seed,
            matchup_idx,
            prev_hp_diff: hp_diff,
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
    new_game(&CORE_REGISTRY, d0, d1, seed, GameConfig::default())
}

#[inline]
fn calc_hp_diff(state: &GameState) -> [i16; 2] {
    let hp0: i16 = state.players[0]
        .characters
        .iter()
        .map(|c| c.hp.max(0) as i16)
        .sum();
    let hp1: i16 = state.players[1]
        .characters
        .iter()
        .map(|c| c.hp.max(0) as i16)
        .sum();
    [hp0 - hp1, hp1 - hp0]
}

#[pyclass]
pub struct BatchEnv {
    envs: Vec<EnvSlot>,
    hp_shaping_coef: f32,
}

#[pymethods]
impl BatchEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, hp_shaping_coef=0.01))]
    fn new(num_envs: usize, seed: u32, hp_shaping_coef: f32) -> Self {
        let envs = (0..num_envs)
            .map(|i| EnvSlot::new(seed.wrapping_add((i as u32) * 1009 + 1), i))
            .collect();
        Self {
            envs,
            hp_shaping_coef,
        }
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Reset all environments and return initial observation tensors.
    fn reset_all<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let n = self.envs.len();
        let mut actor_obs = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut token_ids = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut critic_priv = vec![0.0f32; n * PRIVILEGED_DIM];
        let mut masks = vec![false; n * ACTION_SPACE_SIZE];
        let mut actors = vec![0u8; n];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                .zip(token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                .zip(masks.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                .zip(actors.par_iter_mut())
                .for_each(|(((((slot, a_out), t_out), c_out), m_out), actor_out)| {
                    slot.reset();
                    *actor_out = slot.state.current_actor().unwrap_or(0);
                    encode_observation(
                        &CORE_REGISTRY,
                        &slot.state,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                });
        });

        Ok((
            PyArray1::from_vec(py, actor_obs).reshape([n, ACTOR_OBS_DIM])?,
            PyArray1::from_vec(py, token_ids).reshape([n, NUM_ENTITY_TOKENS])?,
            PyArray1::from_vec(py, critic_priv).reshape([n, PRIVILEGED_DIM])?,
            PyArray1::from_vec(py, masks).reshape([n, ACTION_SPACE_SIZE])?,
            PyArray1::from_vec(py, actors),
        ))
    }

    /// Parallel step across all `num_envs` using Rayon (GIL released).
    /// Returns: `(actor_obs, token_ids, critic_priv, action_mask, next_actors, prev_actors, rewards, dones, winners)`.
    fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let act_slice = actions.as_slice()?;
        let n = self.envs.len();
        if act_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                n,
                act_slice.len()
            )));
        }

        let mut actor_obs = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut token_ids = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut critic_priv = vec![0.0f32; n * PRIVILEGED_DIM];
        let mut masks = vec![false; n * ACTION_SPACE_SIZE];
        let mut next_actors = vec![0u8; n];
        let mut prev_actors = vec![0u8; n];
        let mut rewards = vec![0.0f32; n];
        let mut dones = vec![false; n];
        let mut winners = vec![255u8; n];
        let shaping = self.hp_shaping_coef;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(act_slice.par_iter())
                .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                .zip(token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                .zip(masks.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                .zip(next_actors.par_iter_mut())
                .zip(prev_actors.par_iter_mut())
                .zip(rewards.par_iter_mut())
                .zip(dones.par_iter_mut())
                .zip(winners.par_iter_mut())
                .for_each(
                    |(
                        (((((((((slot, &act_idx), a_out), t_out), c_out), m_out), n_act), p_act), rew), done),
                        win_out,
                    )| {
                        let actor = slot.state.current_actor().unwrap_or(0);
                        *p_act = actor;
                        let is_choose = matches!(
                            slot.state.waiting,
                            WaitingFor::InitActive { .. } | WaitingFor::DefeatedSwitch { .. }
                        );
                        let action = Action::from_index(act_idx as usize, is_choose)
                            .unwrap_or_else(|| {
                                let mut buf = ActionBuf::new();
                                legal_actions(&CORE_REGISTRY, &slot.state, &mut buf);
                                buf.as_slice().first().copied().unwrap_or(Action::DeclareEnd)
                            });

                        let outcome = step(&CORE_REGISTRY, &mut slot.state, action);
                        let new_hp_diff = calc_hp_diff(&slot.state);
                        let delta_hp =
                            (new_hp_diff[actor as usize] - slot.prev_hp_diff[actor as usize]) as f32;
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
                        encode_observation(
                            &CORE_REGISTRY,
                            &slot.state,
                            a_out.try_into().unwrap(),
                            t_out.try_into().unwrap(),
                            c_out.try_into().unwrap(),
                            m_out.try_into().unwrap(),
                        );
                    },
                );
        });

        Ok((
            PyArray1::from_vec(py, actor_obs).reshape([n, ACTOR_OBS_DIM])?,
            PyArray1::from_vec(py, token_ids).reshape([n, NUM_ENTITY_TOKENS])?,
            PyArray1::from_vec(py, critic_priv).reshape([n, PRIVILEGED_DIM])?,
            PyArray1::from_vec(py, masks).reshape([n, ACTION_SPACE_SIZE])?,
            PyArray1::from_vec(py, next_actors),
            PyArray1::from_vec(py, prev_actors),
            PyArray1::from_vec(py, rewards),
            PyArray1::from_vec(py, dones),
            PyArray1::from_vec(py, winners),
        ))
    }

    /// Run Rust alpha-beta tactical search across all environments in parallel (for evaluation / distillation).
    #[pyo3(signature = (depth=2))]
    fn search_actions_batch<'py>(
        &self,
        py: Python<'py>,
        depth: u8,
    ) -> Bound<'py, PyArray1<i64>> {
        let results: Vec<i64> = py.allow_threads(|| {
            self.envs
                .par_iter()
                .map(|slot| {
                    let (act, _) = search_best_action(&CORE_REGISTRY, &slot.state, depth);
                    act.to_index().unwrap_or(57) as i64
                })
                .collect()
        });
        PyArray1::from_vec(py, results)
    }
}

/// Encode a live `genius-invokation` server SSE Notification + Request into model tensors.
#[pyfunction]
fn encode_server_state<'py>(
    py: Python<'py>,
    notif_b64: &str,
    req_b64: &str,
    my_who: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<bool>>,
)> {
    let notif = decode_notification_b64(notif_b64)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let req = decode_request_b64(req_b64).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let state = notif.state.unwrap_or_default();

    let mut actor_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut token_ids = [0i32; NUM_ENTITY_TOKENS];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state(&state, my_who, Some(&req), &mut actor_obs, &mut token_ids, &mut mask);

    Ok((
        PyArray1::from_slice(py, &actor_obs),
        PyArray1::from_slice(py, &token_ids),
        PyArray1::from_slice(py, &mask),
    ))
}

/// Convert a chosen RL action index (from the PyTorch policy) into a guaranteed-legal Base64
/// `pb::Response` for `POST /rooms/:roomId/players/:playerId/actionResponse`.
#[pyfunction]
fn build_server_response(
    notif_b64: &str,
    req_b64: &str,
    my_who: usize,
    chosen_rl_idx: usize,
) -> PyResult<String> {
    let notif = decode_notification_b64(notif_b64)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let req = decode_request_b64(req_b64).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let state = notif.state.unwrap_or_default();

    if let (Some(pb::request::Request::Action(act_req)), Some(p_me), Some(p_opp)) = (
        req.request.as_ref(),
        state.player.get(my_who & 1),
        state.player.get((my_who & 1) ^ 1),
    ) {
        for (i, a) in act_req.action.iter().enumerate() {
            if a.validity == pb::ActionValidity::Valid as i32
                && pb_action_to_rl_index(p_me, p_opp, a) == Some(chosen_rl_idx)
            {
                let resp = pb::Response {
                    response: Some(pb::response::Response::Action(pb::ActionResponse {
                        chosen_action_index: i as i32,
                        used_dice: a.auto_selected_dice.clone(),
                    })),
                };
                return Ok(encode_response_b64(&resp));
            }
        }
    }

    // Fallback to guaranteed-valid heuristic response for non-action phases or unmatched index
    let fallback = choose_heuristic_response(&state, my_who, &req);
    Ok(encode_response_b64(&fallback))
}

#[pymodule]
fn retaim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchEnv>()?;
    m.add_function(wrap_pyfunction!(encode_server_state, m)?)?;
    m.add_function(wrap_pyfunction!(build_server_response, m)?)?;
    m.add("ACTOR_OBS_DIM", ACTOR_OBS_DIM)?;
    m.add("GLOBAL_FEAT_DIM", GLOBAL_FEAT_DIM)?;
    m.add("NUM_ENTITY_TOKENS", NUM_ENTITY_TOKENS)?;
    m.add("TOKEN_FEAT_DIM", TOKEN_FEAT_DIM)?;
    m.add("PRIVILEGED_DIM", PRIVILEGED_DIM)?;
    m.add("ACTION_SPACE_SIZE", ACTION_SPACE_SIZE)?;
    m.add("CATALOG_SIZE", FULL_CATALOG.len())?;
    Ok(())
}
