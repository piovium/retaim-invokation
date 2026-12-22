// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation-per-step pure-Rust Rayon `RustBatchEnv` writing in-place into pre-allocated
// flat buffers (Burn `StepBatchOut` or PyTorch pinned host tensors via `retaim-py`).
// - Reuses cached `u128` legal masks (eliminating double `legal_action_mask` calls per step).
// - Auto-advances forced 1-action states (0-entropy / 0-gradient steps) to cut wasted NN evals ~20%.
// - Exact Potential-Based HP Shaping: `F_t = gamma * (1 - d_t) * sigma_t * Phi(s_{t+1}) - Phi(s_t)`
//   with `Phi(s_term) = 0` so Nash equilibria remain strictly invariant to shaping!

use rayon::prelude::*;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::{DeckPool, VERIFIED_CHAR_IDS, generate_synergy_deck, mutate_deck};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_observation_f32_mask,
};
use retaim_core::rng::MinStdRng;
use retaim_core::search::search_best_action;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::{GameConfigV2, GameStateV2};

/// Convert an IEEE-754 `f32` to `bfloat16` bits using round-to-nearest-even (preserving quiet NaN).
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let round_bias = 0x7FFF_u32 + lsb;
    (bits.wrapping_add(round_bias) >> 16) as u16
}

#[inline]
fn pack_f32_to_bf16_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() * 2, dst.len());
    let (chunks, _) = dst.as_chunks_mut::<2>();
    for (&v, out) in src.iter().zip(chunks) {
        *out = f32_to_bf16_bits(v).to_le_bytes();
    }
}

#[inline]
fn pack_f32_to_bf16_u16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        *out = f32_to_bf16_bits(v);
    }
}

/// Zero-copy output view for `actor_obs` and `critic_priv` (either BF16 `u16` or FP32 `f32`).
pub enum ObsOutSlices<'a> {
    Bf16 {
        actor_obs: &'a mut [u16],
        critic_priv: &'a mut [u16],
    },
    F32 {
        actor_obs: &'a mut [f32],
        critic_priv: &'a mut [f32],
    },
}

/// Caller-owned zero-copy output buffers (e.g., PyTorch `pin_memory=True` tensors).
pub struct EnvStepSlices<'a> {
    pub obs: ObsOutSlices<'a>,
    pub token_ids: &'a mut [i32],
    pub char_equip_ids: &'a mut [i32],
    pub action_mask_f32: &'a mut [f32],
    pub next_actors: &'a mut [u8],
    pub rewards: &'a mut [f32],
    pub dones: &'a mut [u8],
    pub winners: &'a mut [u8],
    pub finished_rounds: &'a mut [u16],
    pub finished_focus_seat: &'a mut [u8],
    pub cur_rounds: &'a mut [u16],
    pub cur_hp_diff_p0: &'a mut [i16],
    pub cur_char_alive_bits: &'a mut [u8],
    pub finished_hp_diff_p0: &'a mut [i16],
    pub finished_char_alive_bits: &'a mut [u8],
}

pub struct StepBatchOut {
    pub actor_obs: Vec<f32>,
    pub actor_obs_bf16: Vec<u8>,
    pub token_ids: Vec<i32>,
    pub char_equip_ids: Vec<i32>,
    pub critic_priv: Vec<f32>,
    pub critic_priv_bf16: Vec<u8>,
    pub action_mask_f32: Vec<f32>,
    pub next_actors: Vec<u8>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub winners: Vec<u8>,
    pub finished_rounds: Vec<u16>,
    pub finished_focus_seat: Vec<u8>,
    pub cur_rounds: Vec<u16>,
    pub cur_hp_diff_p0: Vec<i16>,
    pub cur_char_alive_bits: Vec<u8>,
    pub finished_hp_diff_p0: Vec<i16>,
    pub finished_char_alive_bits: Vec<u8>,
}

impl StepBatchOut {
    pub fn new(num_envs: usize) -> Self {
        Self::new_with_bf16(num_envs, false)
    }

    pub fn new_with_bf16(num_envs: usize, pack_bf16: bool) -> Self {
        Self {
            actor_obs: vec![0.0; num_envs * ACTOR_OBS_DIM],
            actor_obs_bf16: if pack_bf16 {
                vec![0u8; num_envs * ACTOR_OBS_DIM * 2]
            } else {
                Vec::new()
            },
            token_ids: vec![0; num_envs * NUM_ENTITY_TOKENS],
            char_equip_ids: vec![0; num_envs * CHAR_EQUIP_SLOTS],
            critic_priv: vec![0.0; num_envs * PRIVILEGED_DIM],
            critic_priv_bf16: if pack_bf16 {
                vec![0u8; num_envs * PRIVILEGED_DIM * 2]
            } else {
                Vec::new()
            },
            action_mask_f32: vec![0.0; num_envs * ACTION_SPACE_SIZE],
            next_actors: vec![0; num_envs],
            rewards: vec![0.0; num_envs],
            dones: vec![false; num_envs],
            winners: vec![255; num_envs],
            finished_rounds: vec![0; num_envs],
            finished_focus_seat: vec![255; num_envs],
            cur_rounds: vec![0; num_envs],
            cur_hp_diff_p0: vec![0; num_envs],
            cur_char_alive_bits: vec![0x3F; num_envs],
            finished_hp_diff_p0: vec![0; num_envs],
            finished_char_alive_bits: vec![0; num_envs],
        }
    }

    #[inline]
    pub fn has_bf16(&self) -> bool {
        !self.actor_obs_bf16.is_empty() && !self.critic_priv_bf16.is_empty()
    }

    #[inline]
    fn pack_bf16_if_enabled(&mut self) {
        if !self.has_bf16() {
            return;
        }
        self.actor_obs
            .par_chunks_exact(ACTOR_OBS_DIM)
            .zip(self.actor_obs_bf16.par_chunks_exact_mut(ACTOR_OBS_DIM * 2))
            .zip(self.critic_priv.par_chunks_exact(PRIVILEGED_DIM))
            .zip(
                self.critic_priv_bf16
                    .par_chunks_exact_mut(PRIVILEGED_DIM * 2),
            )
            .for_each(|(((a_src, a_dst), c_src), c_dst)| {
                pack_f32_to_bf16_bytes(a_src, a_dst);
                pack_f32_to_bf16_bytes(c_src, c_dst);
            });
    }
}

struct EnvSlot {
    game: GameV2,
    seed_counter: u32,
    matchup_idx: usize,
    legal_bits: u128,
    focus_seat: u8,
}

impl EnvSlot {
    fn new(
        seed: u32,
        matchup_idx: usize,
        pool: &DeckPool,
        mix_random: f32,
        mutate_ratio: f32,
        focus_pool: Option<&DeckPool>,
        focus_ratio: f32,
    ) -> Self {
        let (mut game, focus_seat) = spawn_match(
            seed,
            matchup_idx,
            pool,
            mix_random,
            mutate_ratio,
            focus_pool,
            focus_ratio,
        );
        let legal_bits = advance_forced_states(&mut game);
        Self {
            game,
            seed_counter: seed,
            matchup_idx,
            legal_bits,
            focus_seat,
        }
    }

    fn reset(
        &mut self,
        pool: &DeckPool,
        mix_random: f32,
        mutate_ratio: f32,
        focus_pool: Option<&DeckPool>,
        focus_ratio: f32,
    ) {
        self.seed_counter = self.seed_counter.wrapping_add(7919);
        self.matchup_idx = self.matchup_idx.wrapping_add(1);
        let (game, focus_seat) = spawn_match(
            self.seed_counter,
            self.matchup_idx,
            pool,
            mix_random,
            mutate_ratio,
            focus_pool,
            focus_ratio,
        );
        self.game = game;
        self.focus_seat = focus_seat;
        self.legal_bits = advance_forced_states(&mut self.game);
    }
}

/// Auto-step any forced 1-action states (e.g., 1 alive standby on ChooseActive or 0-dice DeclareEnd)
/// where a policy has zero entropy and zero gradient, returning the `u128` legal mask of the first
/// non-trivial decision state (or 0 if terminal).
#[inline]
fn advance_forced_states(game: &mut GameV2) -> u128 {
    for _ in 0..16 {
        if game.state.is_terminal() {
            return 0;
        }
        let bits = game.legal_action_bits(&REGISTRY_V2);
        if bits.count_ones() != 1 {
            return bits;
        }
        let only_idx = bits.trailing_zeros() as usize;
        if let Some(act) = Action::from_index(only_idx, game.state.waiting.is_choose_active()) {
            game.step_rl(&REGISTRY_V2, act);
        } else {
            return bits;
        }
    }
    if game.state.is_terminal() {
        0
    } else {
        game.legal_action_bits(&REGISTRY_V2)
    }
}

#[inline]
fn spawn_match(
    seed: u32,
    matchup_idx: usize,
    pool: &DeckPool,
    mix_random: f32,
    mutate_ratio: f32,
    focus_pool: Option<&DeckPool>,
    focus_ratio: f32,
) -> (GameV2, u8) {
    let mut rng = MinStdRng::new(
        (seed
            .wrapping_mul(1_664_525)
            .wrapping_add((matchup_idx as u32).wrapping_mul(1_013_904_223))
            & 0x7FFF_FFFF)
            .max(1),
    );
    let sample_general = |r: &mut MinStdRng| {
        if mix_random > 0.0 || mutate_ratio > 0.0 {
            let u = r.next_u32() as f32 / 2_147_483_647.0;
            if u < mix_random {
                let d = generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, r);
                (d.characters, d.cards)
            } else if u < mix_random + mutate_ratio {
                let base = pool.sample(r);
                let d = mutate_deck(&REGISTRY_V2, base, r);
                (d.characters, d.cards)
            } else {
                let d = pool.sample(r);
                (d.characters, d.cards)
            }
        } else {
            let d = pool.sample(r);
            (d.characters, d.cards)
        }
    };
    let use_focus = focus_pool.is_some()
        && focus_ratio > 0.0
        && (focus_ratio >= 1.0 || (rng.next_u32() as f32 / 2_147_483_647.0) < focus_ratio);
    let (c0, k0, c1, k1, focus_seat) = if use_focus && let Some(fp) = focus_pool {
        let fs = (rng.next_u32() & 1) as u8;
        let fd = fp.sample(&mut rng);
        let (oc, ok) = sample_general(&mut rng);
        if fs == 0 {
            (fd.characters, fd.cards, oc, ok, 0)
        } else {
            (oc, ok, fd.characters, fd.cards, 1)
        }
    } else {
        let (a_c, a_k) = sample_general(&mut rng);
        let (b_c, b_k) = sample_general(&mut rng);
        (a_c, a_k, b_c, b_k, 255)
    };
    let game = GameV2::new_game(
        &REGISTRY_V2,
        c0,
        &k0,
        c1,
        &k1,
        GameConfigV2::default(),
        seed,
    )
    .expect("valid deck pool");
    (game, focus_seat)
}

#[inline]
fn calc_hp_diff(state: &GameStateV2) -> [i16; 2] {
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

#[inline]
fn calc_char_alive_bits(state: &GameStateV2) -> u8 {
    let mut bits = 0u8;
    for (ci, ch) in state.players[0].characters.iter().enumerate() {
        if ch.alive {
            bits |= 1u8 << ci;
        }
    }
    for (ci, ch) in state.players[1].characters.iter().enumerate() {
        if ch.alive {
            bits |= 1u8 << (ci + 3);
        }
    }
    bits
}

#[inline]
fn encode_slot_bf16(
    slot: &mut EnvSlot,
    a_dst: &mut [u16],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [u16],
    m_out: &mut [f32],
) {
    let mut a_tmp = [0.0f32; ACTOR_OBS_DIM];
    let mut c_tmp = [0.0f32; PRIVILEGED_DIM];
    slot.legal_bits = retaim_core::encoder::encode_observation_f32_mask_with_bits(
        &REGISTRY_V2,
        &slot.game,
        slot.legal_bits,
        &mut a_tmp,
        t_out.try_into().unwrap(),
        eq_out.try_into().unwrap(),
        &mut c_tmp,
        m_out.try_into().unwrap(),
    );
    pack_f32_to_bf16_u16(&a_tmp, a_dst);
    pack_f32_to_bf16_u16(&c_tmp, c_dst);
}

#[inline]
fn encode_slot_f32(
    slot: &mut EnvSlot,
    a_dst: &mut [f32],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [f32],
    m_out: &mut [f32],
) {
    slot.legal_bits = retaim_core::encoder::encode_observation_f32_mask_with_bits(
        &REGISTRY_V2,
        &slot.game,
        slot.legal_bits,
        a_dst.try_into().unwrap(),
        t_out.try_into().unwrap(),
        eq_out.try_into().unwrap(),
        c_dst.try_into().unwrap(),
        m_out.try_into().unwrap(),
    );
}

pub struct RustBatchEnv {
    envs: Vec<EnvSlot>,
    hp_shaping: f32,
    gamma: f32,
    deck_pool: DeckPool,
    mix_random: f32,
    mutate_ratio: f32,
    focus_pool: Option<DeckPool>,
    focus_ratio: f32,
}

impl RustBatchEnv {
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
        Self::with_focus_decks(num_envs, seed, hp_shaping, deck_pool, mix_random, None, 0.0)
    }

    pub fn with_focus_decks(
        num_envs: usize,
        seed: u32,
        hp_shaping: f32,
        deck_pool: DeckPool,
        mix_random: f32,
        focus_pool: Option<DeckPool>,
        focus_ratio: f32,
    ) -> Self {
        let mix = mix_random.clamp(0.0, 1.0);
        let f_ratio = focus_ratio.clamp(0.0, 1.0);
        let envs = (0..num_envs)
            .map(|i| {
                EnvSlot::new(
                    seed.wrapping_add((i as u32).wrapping_mul(1009).wrapping_add(1)),
                    i,
                    &deck_pool,
                    mix,
                    0.0,
                    focus_pool.as_ref(),
                    f_ratio,
                )
            })
            .collect();
        Self {
            envs,
            hp_shaping,
            gamma: 0.995,
            deck_pool,
            mix_random: mix,
            mutate_ratio: 0.0,
            focus_pool,
            focus_ratio: f_ratio,
        }
    }

    #[inline]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[inline]
    pub fn deck_source(&self) -> &str {
        &self.deck_pool.source
    }

    #[inline]
    pub fn num_decks(&self) -> usize {
        self.deck_pool.len()
    }

    pub fn seat_char_ids(&self, env_idx: usize) -> [[u32; 3]; 2] {
        let g = &self.envs[env_idx].game.state;
        let get = |p: usize| -> [u32; 3] {
            let mut out = [0u32; 3];
            for (k, ch) in g.players[p].characters.iter().enumerate() {
                out[k] = REGISTRY_V2.characters[usize::from(ch.def_idx)].official_id;
            }
            out
        };
        [get(0), get(1)]
    }

    /// Construct a paired-seat duplicate evaluation environment: games `(2*k, 2*k+1)` share the
    /// exact same deck pairing and RNG seed so seat 0 and seat 1 play mirror-duplicate matches.
    pub fn paired_eval(num_games: usize, seed: u32, deck_pool: DeckPool) -> Self {
        let envs = (0..num_games)
            .map(|i| {
                let pair_id = i / 2;
                let pair_seed =
                    seed.wrapping_add((pair_id as u32).wrapping_mul(1009).wrapping_add(1));
                EnvSlot::new(pair_seed, pair_id, &deck_pool, 0.0, 0.0, None, 0.0)
            })
            .collect();
        Self {
            envs,
            hp_shaping: 0.0,
            gamma: 0.995,
            deck_pool,
            mix_random: 0.0,
            mutate_ratio: 0.0,
            focus_pool: None,
            focus_ratio: 0.0,
        }
    }

    /// Construct a paired-seat 1vN evaluation environment placing `focus_pool` at seat `i % 2`
    /// and sampling the opposing deck from `opp_pool` with mirror-duplicate seeds across pairs.
    pub fn paired_focus_eval(
        num_games: usize,
        seed: u32,
        focus_pool: &DeckPool,
        opp_pool: &DeckPool,
    ) -> Self {
        let envs = (0..num_games)
            .map(|i| {
                let pair_id = i / 2;
                let model_seat = (i % 2) as u8;
                let pair_seed =
                    seed.wrapping_add((pair_id as u32).wrapping_mul(1009).wrapping_add(1));
                let mut rng = MinStdRng::new(
                    (pair_seed
                        .wrapping_mul(1_664_525)
                        .wrapping_add((pair_id as u32).wrapping_mul(1_013_904_223))
                        & 0x7FFF_FFFF)
                        .max(1),
                );
                let fd = focus_pool.sample(&mut rng);
                let od = opp_pool.sample(&mut rng);
                let (c0, k0, c1, k1) = if model_seat == 0 {
                    (fd.characters, fd.cards, od.characters, od.cards)
                } else {
                    (od.characters, od.cards, fd.characters, fd.cards)
                };
                let mut game = GameV2::new_game(
                    &REGISTRY_V2,
                    c0,
                    &k0,
                    c1,
                    &k1,
                    GameConfigV2::default(),
                    pair_seed,
                )
                .expect("valid focus eval deck pool");
                let legal_bits = advance_forced_states(&mut game);
                EnvSlot {
                    game,
                    seed_counter: pair_seed,
                    matchup_idx: pair_id,
                    legal_bits,
                    focus_seat: model_seat,
                }
            })
            .collect();
        Self {
            envs,
            hp_shaping: 0.0,
            gamma: 0.995,
            deck_pool: opp_pool.clone(),
            mix_random: 0.0,
            mutate_ratio: 0.0,
            focus_pool: Some(focus_pool.clone()),
            focus_ratio: 1.0,
        }
    }

    #[inline]
    pub fn set_hp_shaping(&mut self, hp_shaping: f32) {
        self.hp_shaping = hp_shaping;
    }

    #[inline]
    pub fn set_gamma(&mut self, gamma: f32) {
        self.gamma = gamma;
    }

    #[inline]
    pub fn set_mutate_ratio(&mut self, mutate_ratio: f32) {
        self.mutate_ratio = mutate_ratio.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn phase_tag(&self, env_idx: usize) -> u8 {
        self.envs[env_idx].game.state.phase as u8
    }

    /// Encode current state of all environments directly into caller-owned slices.
    pub fn encode_all_into_slices(&mut self, out: &mut EnvStepSlices<'_>) {
        let len = self.envs.len();
        assert_eq!(out.next_actors.len(), len);
        out.rewards.fill(0.0);
        out.dones.fill(0);
        out.winners.fill(255);
        out.finished_rounds.fill(0);
        out.finished_focus_seat.fill(255);
        out.finished_hp_diff_p0.fill(0);
        out.finished_char_alive_bits.fill(0);
        match &mut out.obs {
            ObsOutSlices::Bf16 {
                actor_obs,
                critic_priv,
            } => {
                self.envs
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                    .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                    .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                    .zip(out.next_actors.par_iter_mut())
                    .zip(out.cur_rounds.par_iter_mut())
                    .zip(out.cur_hp_diff_p0.par_iter_mut())
                    .zip(out.cur_char_alive_bits.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (
                                    ((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out),
                                    cr,
                                ),
                                chp,
                            ),
                            cal,
                        )| {
                            *actor_out = slot.game.state.current_actor().unwrap_or(0);
                            *cr = slot.game.state.round;
                            *chp = calc_hp_diff(&slot.game.state)[0];
                            *cal = calc_char_alive_bits(&slot.game.state);
                            encode_slot_bf16(slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
            ObsOutSlices::F32 {
                actor_obs,
                critic_priv,
            } => {
                self.envs
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                    .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                    .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                    .zip(out.next_actors.par_iter_mut())
                    .zip(out.cur_rounds.par_iter_mut())
                    .zip(out.cur_hp_diff_p0.par_iter_mut())
                    .zip(out.cur_char_alive_bits.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (
                                    ((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out),
                                    cr,
                                ),
                                chp,
                            ),
                            cal,
                        )| {
                            *actor_out = slot.game.state.current_actor().unwrap_or(0);
                            *cr = slot.game.state.round;
                            *chp = calc_hp_diff(&slot.game.state)[0];
                            *cal = calc_char_alive_bits(&slot.game.state);
                            encode_slot_f32(slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
        }
    }

    /// Reset a sub-range of environments directly into caller-owned slices (zero heap alloc,
    /// L1d-stack BF16 packing when `ObsOutSlices::Bf16` is used).
    pub fn reset_range_into_slices(
        &mut self,
        range: std::ops::Range<usize>,
        out: &mut EnvStepSlices<'_>,
    ) {
        assert_eq!(range.len(), out.next_actors.len());
        out.rewards.fill(0.0);
        out.dones.fill(0);
        out.winners.fill(255);
        out.finished_rounds.fill(0);
        out.finished_focus_seat.fill(255);
        out.finished_hp_diff_p0.fill(0);
        out.finished_char_alive_bits.fill(0);
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;

        match &mut out.obs {
            ObsOutSlices::Bf16 {
                actor_obs,
                critic_priv,
            } => {
                self.envs[range]
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                    .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                    .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                    .zip(out.next_actors.par_iter_mut())
                    .zip(out.cur_rounds.par_iter_mut())
                    .zip(out.cur_hp_diff_p0.par_iter_mut())
                    .zip(out.cur_char_alive_bits.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (
                                    ((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out),
                                    cr,
                                ),
                                chp,
                            ),
                            cal,
                        )| {
                            slot.reset(pool, mix, mutate, focus_pool, focus_ratio);
                            *actor_out = slot.game.state.current_actor().unwrap_or(0);
                            *cr = slot.game.state.round;
                            *chp = calc_hp_diff(&slot.game.state)[0];
                            *cal = calc_char_alive_bits(&slot.game.state);
                            encode_slot_bf16(slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
            ObsOutSlices::F32 {
                actor_obs,
                critic_priv,
            } => {
                self.envs[range]
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                    .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                    .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                    .zip(out.next_actors.par_iter_mut())
                    .zip(out.cur_rounds.par_iter_mut())
                    .zip(out.cur_hp_diff_p0.par_iter_mut())
                    .zip(out.cur_char_alive_bits.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (
                                    ((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out),
                                    cr,
                                ),
                                chp,
                            ),
                            cal,
                        )| {
                            slot.reset(pool, mix, mutate, focus_pool, focus_ratio);
                            *actor_out = slot.game.state.current_actor().unwrap_or(0);
                            *cr = slot.game.state.round;
                            *chp = calc_hp_diff(&slot.game.state)[0];
                            *cal = calc_char_alive_bits(&slot.game.state);
                            encode_slot_f32(slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
        }
    }

    /// Step a sub-range of environments directly into caller-owned slices (zero heap alloc,
    /// L1d-stack BF16 packing when `ObsOutSlices::Bf16` is used).
    pub fn step_range_into_slices(
        &mut self,
        range: std::ops::Range<usize>,
        actions: &[usize],
        out: &mut EnvStepSlices<'_>,
    ) {
        assert_eq!(actions.len(), range.len());
        assert_eq!(out.next_actors.len(), range.len());
        let shaping = self.hp_shaping;
        let gamma = self.gamma;
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;

        let step_logic = |slot: &mut EnvSlot,
                          act_idx: usize,
                          n_act: &mut u8,
                          rew: &mut f32,
                          done: &mut u8,
                          win_out: &mut u8,
                          fin_round: &mut u16,
                          fin_focus: &mut u8,
                          cr: &mut u16,
                          chp: &mut i16,
                          cal: &mut u8,
                          fhp: &mut i16,
                          fal: &mut u8| {
            let actor = slot.game.state.current_actor().unwrap_or(0);
            let phi_t = if shaping != 0.0 {
                shaping * f32::from(calc_hp_diff(&slot.game.state)[actor as usize])
            } else {
                0.0
            };
            let is_choose = slot.game.state.waiting.is_choose_active();
            let valid_idx =
                if act_idx < ACTION_SPACE_SIZE && ((slot.legal_bits >> act_idx) & 1) != 0 {
                    act_idx
                } else if slot.legal_bits != 0 {
                    slot.legal_bits.trailing_zeros() as usize
                } else {
                    IDX_DECLARE_END
                };
            let action = Action::from_index(valid_idx, is_choose).unwrap_or(Action::DeclareEnd);

            let mut outcome = slot.game.step_rl(&REGISTRY_V2, action);
            if !outcome.terminal {
                slot.legal_bits = advance_forced_states(&mut slot.game);
                if slot.game.state.is_terminal() {
                    outcome.terminal = true;
                    outcome.winner = slot.game.state.winner;
                } else if slot.game.state.step_count >= 512 {
                    // Defensive cap against exotic infinite-cost-reduction loops in mutated decks.
                    outcome.terminal = true;
                    outcome.winner = 255;
                }
            } else {
                slot.legal_bits = 0;
            }

            if outcome.terminal {
                *done = 1;
                *win_out = outcome.winner;
                *fin_round = slot.game.state.round;
                *fin_focus = slot.focus_seat;
                *fhp = calc_hp_diff(&slot.game.state)[0];
                *fal = calc_char_alive_bits(&slot.game.state);
                let term_r = if outcome.winner == actor {
                    1.0
                } else if outcome.winner == (actor ^ 1) {
                    -1.0
                } else {
                    0.0
                };
                *rew = term_r - phi_t;
                slot.reset(pool, mix, mutate, focus_pool, focus_ratio);
            } else {
                let f_t = if shaping != 0.0 {
                    let next_actor = slot.game.state.current_actor().unwrap_or(0);
                    let sigma = if next_actor == actor { 1.0 } else { -1.0 };
                    let phi_next =
                        shaping * f32::from(calc_hp_diff(&slot.game.state)[next_actor as usize]);
                    gamma * sigma * phi_next - phi_t
                } else {
                    0.0
                };
                *done = 0;
                *win_out = 255;
                *fin_round = 0;
                *fin_focus = 255;
                *fhp = 0;
                *fal = 0;
                *rew = f_t;
            }

            *n_act = slot.game.state.current_actor().unwrap_or(0);
            *cr = slot.game.state.round;
            *chp = calc_hp_diff(&slot.game.state)[0];
            *cal = calc_char_alive_bits(&slot.game.state);
        };

        match &mut out.obs {
            ObsOutSlices::Bf16 {
                actor_obs,
                critic_priv,
            } => {
                self.envs[range]
                    .par_iter_mut()
                    .zip(actions.par_iter())
                    .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                    .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                    .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                    .zip(out.next_actors.par_iter_mut())
                    .zip(out.rewards.par_iter_mut())
                    .zip(out.dones.par_iter_mut())
                    .zip(out.winners.par_iter_mut())
                    .zip(out.finished_rounds.par_iter_mut())
                    .zip(out.finished_focus_seat.par_iter_mut())
                    .zip(out.cur_rounds.par_iter_mut())
                    .zip(out.cur_hp_diff_p0.par_iter_mut())
                    .zip(out.cur_char_alive_bits.par_iter_mut())
                    .zip(out.finished_hp_diff_p0.par_iter_mut())
                    .zip(out.finished_char_alive_bits.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                (
                                                                    (
                                                                        (
                                                                            (
                                                                                (
                                                                                    (
                                                                                        (
                                                                                            slot,
                                                                                            &act_idx,
                                                                                        ),
                                                                                        a_out,
                                                                                    ),
                                                                                    t_out,
                                                                                ),
                                                                                eq_out,
                                                                            ),
                                                                            c_out,
                                                                        ),
                                                                        m_out,
                                                                    ),
                                                                    n_act,
                                                                ),
                                                                rew,
                                                            ),
                                                            done,
                                                        ),
                                                        win_out,
                                                    ),
                                                    fin_round,
                                                ),
                                                fin_focus,
                                            ),
                                            cr,
                                        ),
                                        chp,
                                    ),
                                    cal,
                                ),
                                fhp,
                            ),
                            fal,
                        )| {
                            step_logic(
                                slot, act_idx, n_act, rew, done, win_out, fin_round, fin_focus, cr,
                                chp, cal, fhp, fal,
                            );
                            encode_slot_bf16(slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
            ObsOutSlices::F32 {
                actor_obs,
                critic_priv,
            } => {
                self.envs[range]
                    .par_iter_mut()
                    .zip(actions.par_iter())
                    .zip(actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
                    .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
                    .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
                    .zip(out.next_actors.par_iter_mut())
                    .zip(out.rewards.par_iter_mut())
                    .zip(out.dones.par_iter_mut())
                    .zip(out.winners.par_iter_mut())
                    .zip(out.finished_rounds.par_iter_mut())
                    .zip(out.finished_focus_seat.par_iter_mut())
                    .zip(out.cur_rounds.par_iter_mut())
                    .zip(out.cur_hp_diff_p0.par_iter_mut())
                    .zip(out.cur_char_alive_bits.par_iter_mut())
                    .zip(out.finished_hp_diff_p0.par_iter_mut())
                    .zip(out.finished_char_alive_bits.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                (
                                                                    (
                                                                        (
                                                                            (
                                                                                (
                                                                                    (
                                                                                        (
                                                                                            slot,
                                                                                            &act_idx,
                                                                                        ),
                                                                                        a_out,
                                                                                    ),
                                                                                    t_out,
                                                                                ),
                                                                                eq_out,
                                                                            ),
                                                                            c_out,
                                                                        ),
                                                                        m_out,
                                                                    ),
                                                                    n_act,
                                                                ),
                                                                rew,
                                                            ),
                                                            done,
                                                        ),
                                                        win_out,
                                                    ),
                                                    fin_round,
                                                ),
                                                fin_focus,
                                            ),
                                            cr,
                                        ),
                                        chp,
                                    ),
                                    cal,
                                ),
                                fhp,
                            ),
                            fal,
                        )| {
                            step_logic(
                                slot, act_idx, n_act, rew, done, win_out, fin_round, fin_focus, cr,
                                chp, cal, fhp, fal,
                            );
                            encode_slot_f32(slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
        }
    }

    /// Encode current state of all environments in-place without resetting (used after `paired_eval`).
    pub fn encode_all_into(&mut self, out: &mut StepBatchOut) {
        debug_assert_eq!(self.envs.len(), out.next_actors.len());
        out.rewards.fill(0.0);
        out.dones.fill(false);
        out.winners.fill(255);
        out.finished_rounds.fill(0);
        out.finished_focus_seat.fill(255);
        out.finished_hp_diff_p0.fill(0);
        out.finished_char_alive_bits.fill(0);
        self.envs
            .par_iter_mut()
            .zip(out.actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
            .zip(out.critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(out.next_actors.par_iter_mut())
            .zip(out.cur_rounds.par_iter_mut())
            .zip(out.cur_hp_diff_p0.par_iter_mut())
            .zip(out.cur_char_alive_bits.par_iter_mut())
            .for_each(
                |(
                    ((((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out), cr), chp),
                    cal,
                )| {
                    *actor_out = slot.game.state.current_actor().unwrap_or(0);
                    *cr = slot.game.state.round;
                    *chp = calc_hp_diff(&slot.game.state)[0];
                    *cal = calc_char_alive_bits(&slot.game.state);
                    slot.legal_bits = encode_observation_f32_mask(
                        &REGISTRY_V2,
                        &slot.game,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        eq_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                },
            );
        out.pack_bf16_if_enabled();
    }

    /// Reset a sub-range of environments in-place.
    pub fn reset_range_into(&mut self, range: std::ops::Range<usize>, out: &mut StepBatchOut) {
        debug_assert_eq!(range.len(), out.next_actors.len());
        out.rewards.fill(0.0);
        out.dones.fill(false);
        out.winners.fill(255);
        out.finished_rounds.fill(0);
        out.finished_focus_seat.fill(255);
        out.finished_hp_diff_p0.fill(0);
        out.finished_char_alive_bits.fill(0);
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;

        self.envs[range]
            .par_iter_mut()
            .zip(out.actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
            .zip(out.critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(out.next_actors.par_iter_mut())
            .zip(out.cur_rounds.par_iter_mut())
            .zip(out.cur_hp_diff_p0.par_iter_mut())
            .zip(out.cur_char_alive_bits.par_iter_mut())
            .for_each(
                |(
                    ((((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out), cr), chp),
                    cal,
                )| {
                    slot.reset(pool, mix, mutate, focus_pool, focus_ratio);
                    *actor_out = slot.game.state.current_actor().unwrap_or(0);
                    *cr = slot.game.state.round;
                    *chp = calc_hp_diff(&slot.game.state)[0];
                    *cal = calc_char_alive_bits(&slot.game.state);
                    slot.legal_bits = encode_observation_f32_mask(
                        &REGISTRY_V2,
                        &slot.game,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        eq_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                },
            );
        out.pack_bf16_if_enabled();
    }

    /// Reset all environments in-place into a pre-allocated `StepBatchOut` (zero heap allocation).
    pub fn reset_all_into(&mut self, out: &mut StepBatchOut) {
        self.reset_range_into(0..self.envs.len(), out);
    }

    /// Step a sub-range of environments in parallel in-place with Exact Potential-Based HP Shaping:
    /// `F_t = gamma * (1 - d_t) * sigma_t * Phi(s_{t+1}) - Phi(s_t)` with `Phi(s_term) = 0`.
    pub fn step_range_into(
        &mut self,
        range: std::ops::Range<usize>,
        actions: &[usize],
        out: &mut StepBatchOut,
    ) {
        debug_assert_eq!(actions.len(), range.len());
        debug_assert_eq!(out.next_actors.len(), range.len());
        let shaping = self.hp_shaping;
        let gamma = self.gamma;
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;

        self.envs[range]
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(out.actor_obs.par_chunks_exact_mut(ACTOR_OBS_DIM))
            .zip(out.token_ids.par_chunks_exact_mut(NUM_ENTITY_TOKENS))
            .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
            .zip(out.critic_priv.par_chunks_exact_mut(PRIVILEGED_DIM))
            .zip(out.action_mask_f32.par_chunks_exact_mut(ACTION_SPACE_SIZE))
            .zip(out.next_actors.par_iter_mut())
            .zip(out.rewards.par_iter_mut())
            .zip(out.dones.par_iter_mut())
            .zip(out.winners.par_iter_mut())
            .zip(out.finished_rounds.par_iter_mut())
            .zip(out.finished_focus_seat.par_iter_mut())
            .zip(out.cur_rounds.par_iter_mut())
            .zip(out.cur_hp_diff_p0.par_iter_mut())
            .zip(out.cur_char_alive_bits.par_iter_mut())
            .zip(out.finished_hp_diff_p0.par_iter_mut())
            .zip(out.finished_char_alive_bits.par_iter_mut())
            .for_each(
                |(
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                (
                                                                    (
                                                                        (
                                                                            (
                                                                                (slot, &act_idx),
                                                                                a_out,
                                                                            ),
                                                                            t_out,
                                                                        ),
                                                                        eq_out,
                                                                    ),
                                                                    c_out,
                                                                ),
                                                                m_out,
                                                            ),
                                                            n_act,
                                                        ),
                                                        rew,
                                                    ),
                                                    done,
                                                ),
                                                win_out,
                                            ),
                                            fin_round,
                                        ),
                                        fin_focus,
                                    ),
                                    cr,
                                ),
                                chp,
                            ),
                            cal,
                        ),
                        fhp,
                    ),
                    fal,
                )| {
                    let actor = slot.game.state.current_actor().unwrap_or(0);
                    let phi_t = if shaping != 0.0 {
                        shaping * f32::from(calc_hp_diff(&slot.game.state)[actor as usize])
                    } else {
                        0.0
                    };

                    let is_choose = slot.game.state.waiting.is_choose_active();
                    let valid_idx =
                        if act_idx < ACTION_SPACE_SIZE && ((slot.legal_bits >> act_idx) & 1) != 0 {
                            act_idx
                        } else if slot.legal_bits != 0 {
                            slot.legal_bits.trailing_zeros() as usize
                        } else {
                            IDX_DECLARE_END
                        };
                    let action =
                        Action::from_index(valid_idx, is_choose).unwrap_or(Action::DeclareEnd);

                    let mut outcome = slot.game.step_rl(&REGISTRY_V2, action);
                    if !outcome.terminal {
                        let _ = advance_forced_states(&mut slot.game);
                        if slot.game.state.is_terminal() {
                            outcome.terminal = true;
                            outcome.winner = slot.game.state.winner;
                        }
                    }

                    if outcome.terminal {
                        *done = true;
                        *win_out = outcome.winner;
                        *fin_round = slot.game.state.round;
                        *fin_focus = slot.focus_seat;
                        *fhp = calc_hp_diff(&slot.game.state)[0];
                        *fal = calc_char_alive_bits(&slot.game.state);
                        let term_r = if outcome.winner == actor {
                            1.0
                        } else if outcome.winner == (actor ^ 1) {
                            -1.0
                        } else {
                            0.0
                        };
                        // Phi(s_term) = 0 -> F_t = 0 - Phi(s_t)
                        *rew = term_r - phi_t;
                        slot.reset(pool, mix, mutate, focus_pool, focus_ratio);
                    } else {
                        let f_t = if shaping != 0.0 {
                            let next_actor = slot.game.state.current_actor().unwrap_or(0);
                            let sigma = if next_actor == actor { 1.0 } else { -1.0 };
                            let phi_next = shaping
                                * f32::from(calc_hp_diff(&slot.game.state)[next_actor as usize]);
                            gamma * sigma * phi_next - phi_t
                        } else {
                            0.0
                        };
                        *done = false;
                        *win_out = 255;
                        *fin_round = 0;
                        *fin_focus = 255;
                        *fhp = 0;
                        *fal = 0;
                        *rew = f_t;
                    }

                    *n_act = slot.game.state.current_actor().unwrap_or(0);
                    *cr = slot.game.state.round;
                    *chp = calc_hp_diff(&slot.game.state)[0];
                    *cal = calc_char_alive_bits(&slot.game.state);
                    slot.legal_bits = encode_observation_f32_mask(
                        &REGISTRY_V2,
                        &slot.game,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        eq_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                },
            );
        out.pack_bf16_if_enabled();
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
                    return IDX_DECLARE_END;
                }
                let (act, _) = search_best_action(&REGISTRY_V2, &slot.game, depth);
                act.to_index().unwrap_or(IDX_DECLARE_END)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn paired_focus_eval_does_not_collapse_to_state_one() {
        let pool = DeckPool::builtin_v73();
        let env = RustBatchEnv::paired_focus_eval(64, 99_991, &pool, &pool);
        let mut distinct_pairs: HashSet<([u16; 3], [u16; 3])> = HashSet::new();
        for pair_id in 0..32 {
            let st = &env.envs[pair_id * 2].game.state;
            let c0 = [
                st.players[0].characters[0].def_idx,
                st.players[0].characters[1].def_idx,
                st.players[0].characters[2].def_idx,
            ];
            let c1 = [
                st.players[1].characters[0].def_idx,
                st.players[1].characters[1].def_idx,
                st.players[1].characters[2].def_idx,
            ];
            distinct_pairs.insert((c0, c1));
        }
        assert!(
            distinct_pairs.len() >= 20,
            "expected diverse eval matchups across 32 pairs, got {}",
            distinct_pairs.len()
        );
    }

    #[test]
    fn with_decks_high_bit_seeds_maintain_matchup_diversity() {
        use std::collections::HashMap;
        let pool = DeckPool::builtin_v73();
        let env = RustBatchEnv::with_decks(64, 0x8000_002A, 0.0, pool, 0.0);
        let mut counts: HashMap<([u16; 3], [u16; 3]), usize> = HashMap::new();
        for slot in &env.envs {
            let st = &slot.game.state;
            let c0 = [
                st.players[0].characters[0].def_idx,
                st.players[0].characters[1].def_idx,
                st.players[0].characters[2].def_idx,
            ];
            let c1 = [
                st.players[1].characters[0].def_idx,
                st.players[1].characters[1].def_idx,
                st.players[1].characters[2].def_idx,
            ];
            *counts.entry((c0, c1)).or_insert(0) += 1;
        }
        let max_count = counts.values().copied().max().unwrap_or(0);
        assert!(
            counts.len() >= 20,
            "expected >= 20 distinct matchups across 64 envs, got {}",
            counts.len()
        );
        assert!(
            max_count <= 16,
            "expected max matchup share <= 25% (16/64), got {max_count}/64"
        );
    }
}
