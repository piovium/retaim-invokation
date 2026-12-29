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
use retaim_core::deck_pool::{
    DeckPool, DeckSamplingConfig, OwnedDeckSpec, SynthTier, VERIFIED_CHAR_IDS,
    compute_effective_deck_weights, generate_synergy_deck, generate_synth_deck_v2, mutate_deck,
    mutate_deck_tech,
};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, GLOBAL_FEAT_DIM, MY_DECK_SLOTS, NUM_ENTITY_TOKENS,
    OPP_DECK_TOK_IDX, OPP_HAND_SLOTS, PRIVILEGED_DIM, TOKEN_FEAT_DIM, encode_my_deck_ids,
    encode_observation_f32_mask_with_bits, encode_opp_hand_ids,
};
use retaim_core::encoder_v10::{
    V10_PRIVILEGED_DIM, V10_SCHEMA_VERSION, encode_observation_f32_mask_with_bits_v10,
};
use retaim_core::encoder_v12::{
    V12_ACTOR_OBS_DIM, V12_GLOBAL_FEAT_DIM, V12_MY_PILE_BAG_SLOTS, V12_NUM_ENTITY_TOKENS,
    V12_OPP_DECK_TOK_IDX, V12_OPP_PLAYED_BAG_SLOTS, V12_PRIVILEGED_DIM, V12_SCHEMA_VERSION,
    V12_TOKEN_FEAT_DIM, encode_my_pile_bag_ids, encode_observation_f32_mask_with_bits_v12,
    encode_opp_played_bag_ids,
};
use retaim_core::rng::MinStdRng;
use retaim_core::search::search_best_action;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::generated::hooks::{DEFAULT_FAST_OP_NUMS, FAST_OP_NUMS_LEN, FastOpNums};
use retaim_core::v2::state::{GameConfigV2, GameStateV2, WaitingV2};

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
    pub opp_hand_ids: Option<&'a mut [i32]>,
    pub my_deck_ids: Option<&'a mut [i32]>,
    pub cur_nrs_packed: Option<&'a mut [u32]>,
    pub finished_first_ko_who: Option<&'a mut [u8]>,
    pub finished_first_ko_round: Option<&'a mut [u8]>,
    pub finished_slice_id: Option<&'a mut [u8]>,
    pub my_pile_bag_ids: Option<&'a mut [i32]>,
    pub opp_played_bag_ids: Option<&'a mut [i32]>,
}

/// 4-slice balanced v9 curriculum configuration (`Sharp`, `SynthDeckV2`, `Universal quantile`, `Focus/Cross`).
#[derive(Clone, Debug)]
pub struct V9CurriculumConfig {
    sharp_pool: DeckPool,
    quantile_bands: [Vec<usize>; 4],
    band_cum_weights: [Vec<f32>; 4],
    band_total_weights: [f32; 4],
    slice_cdf: [f32; 4],
    sharp_mirror_prob: f32,
    cross_slice_sharp_prob: f32,
}

impl V9CurriculumConfig {
    pub fn build(deck_pool: &DeckPool, sharp_pool: DeckPool, slice_probs: [f32; 4]) -> Self {
        Self::build_with_mirror(deck_pool, sharp_pool, slice_probs, 0.0)
    }

    pub fn build_with_mirror(
        deck_pool: &DeckPool,
        sharp_pool: DeckPool,
        slice_probs: [f32; 4],
        sharp_mirror_prob: f32,
    ) -> Self {
        let mut probs = slice_probs;
        let sum: f32 = probs.iter().copied().sum();
        if !sum.is_finite() || sum <= 0.0 {
            probs = [0.25, 0.20, 0.40, 0.15];
        }
        let norm = probs.iter().copied().sum::<f32>().max(1e-6);
        let mut slice_cdf = [0.0f32; 4];
        let mut acc = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            acc += p / norm;
            slice_cdf[i] = acc;
        }
        slice_cdf[3] = 1.0;

        let n = deck_pool.decks.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| {
            let wa = deck_pool.decks[a].weight;
            let wb = deck_pool.decks[b].weight;
            let fa = if wa.is_finite() { wa } else { 1.0 };
            let fb = if wb.is_finite() { wb } else { 1.0 };
            fa.total_cmp(&fb)
        });

        let mut quantile_bands: [Vec<usize>; 4] = std::array::from_fn(|_| Vec::new());
        if n < 4 {
            for band in &mut quantile_bands {
                band.extend_from_slice(&order);
            }
        } else {
            for (b, band) in quantile_bands.iter_mut().enumerate() {
                let start = (b * n) / 4;
                let end = ((b + 1) * n) / 4;
                band.extend_from_slice(&order[start..end]);
            }
        }

        let mut band_cum_weights: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        let mut band_total_weights = [0.0f32; 4];
        for b in 0..4usize {
            let mut bacc = 0.0f32;
            band_cum_weights[b].reserve(quantile_bands[b].len());
            for &idx in &quantile_bands[b] {
                let raw_w = deck_pool.decks[idx].weight;
                let w = if raw_w.is_finite() {
                    raw_w.max(0.01)
                } else {
                    1.0
                };
                bacc += w;
                band_cum_weights[b].push(bacc);
            }
            band_total_weights[b] = bacc;
        }

        let eff_mirror = if sharp_mirror_prob.is_finite() {
            sharp_mirror_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };

        Self {
            sharp_pool,
            quantile_bands,
            band_cum_weights,
            band_total_weights,
            slice_cdf,
            sharp_mirror_prob: eff_mirror,
            cross_slice_sharp_prob: 0.0,
        }
    }

    /// Apply Stage-1 deck de-skewing (`12.2b`) to within-band quantile CDFs and Slice 1/2
    /// cross-slice sharp pairing probability.
    pub fn apply_deskew(&mut self, deck_pool: &DeckPool, cfg: DeckSamplingConfig) {
        let eff_weights = compute_effective_deck_weights(&deck_pool.decks, cfg);
        for b in 0..4usize {
            self.band_cum_weights[b].clear();
            self.band_cum_weights[b].reserve(self.quantile_bands[b].len());
            let mut bacc = 0.0f32;
            for &idx in &self.quantile_bands[b] {
                let w = eff_weights.get(idx).copied().unwrap_or(1.0);
                bacc += w;
                self.band_cum_weights[b].push(bacc);
            }
            self.band_total_weights[b] = bacc;
        }
        self.cross_slice_sharp_prob = if cfg.cross_slice_sharp_prob.is_finite() {
            cfg.cross_slice_sharp_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    #[inline]
    fn sample_band<'a>(
        &self,
        pool: &'a DeckPool,
        band: usize,
        rng: &mut MinStdRng,
    ) -> &'a OwnedDeckSpec {
        let b = band.min(3);
        let indices = &self.quantile_bands[b];
        if indices.is_empty() {
            return pool.sample(rng);
        }
        let u = (rng.next_u32() as f32 / 2_147_483_647.0) * self.band_total_weights[b];
        let pos = self.band_cum_weights[b]
            .partition_point(|&w| w < u)
            .min(indices.len() - 1);
        &pool.decks[indices[pos]]
    }
}

/// Snapshot captured before stepping for idle-CPU 9-ply lethal mining.
pub struct LethalCandidate {
    pub game: Box<GameV2>,
    pub legal_bits: u128,
    pub model_argmax: i32,
}

/// Pack compact non-terminal resource state (`NRS`) telemetry into 32 bits:
/// `p0_en:4 | p1_en:4 | p0_hand:4 | p1_hand:4 | p0_board:4 | p1_board:4 | cur_phase:4 | ko_bits:2`.
#[inline]
pub fn pack_nrs_u32(state: &GameStateV2, first_ko_who: u8) -> u32 {
    let p_en = |p: usize| -> u32 {
        let sum: i32 = state.players[p]
            .characters
            .iter()
            .filter(|c| c.alive)
            .map(|c| {
                retaim_core::encoder::char_disp_energy(&REGISTRY_V2, c)
                    .0
                    .clamp(0, 15)
            })
            .sum();
        sum.clamp(0, 15) as u32
    };
    let p0_en = p_en(0);
    let p1_en = p_en(1);
    let p0_hand = state.players[0].hands.len().min(15) as u32;
    let p1_hand = state.players[1].hands.len().min(15) as u32;
    let p0_board =
        (state.players[0].summons.len() + state.players[0].supports.len()).min(15) as u32;
    let p1_board =
        (state.players[1].summons.len() + state.players[1].supports.len()).min(15) as u32;
    let cur_phase = (state.phase as u32) & 0xF;
    let ko_bits = match first_ko_who {
        0 => 0u32,
        1 => 1u32,
        2 => 2u32,
        _ => 3u32,
    };
    p0_en
        | (p1_en << 4)
        | (p0_hand << 8)
        | (p1_hand << 12)
        | (p0_board << 16)
        | (p1_board << 20)
        | (cur_phase << 24)
        | (ko_bits << 28)
}

#[inline]
fn write_opp_hand_range(envs: &[EnvSlot], out: &mut [i32]) {
    debug_assert_eq!(out.len(), envs.len() * OPP_HAND_SLOTS);
    envs.par_iter()
        .zip(out.par_chunks_exact_mut(OPP_HAND_SLOTS))
        .for_each(|(slot, dst)| {
            let arr: &mut [i32; OPP_HAND_SLOTS] = dst.try_into().unwrap();
            encode_opp_hand_ids(&slot.game, arr);
        });
}

#[inline]
fn write_v12_bag_slices(envs: &[EnvSlot], out: &mut EnvStepSlices<'_>) {
    if let Some(mb) = out.my_pile_bag_ids.as_deref_mut() {
        debug_assert_eq!(mb.len(), envs.len() * V12_MY_PILE_BAG_SLOTS);
        envs.par_iter()
            .zip(mb.par_chunks_exact_mut(V12_MY_PILE_BAG_SLOTS))
            .for_each(|(slot, dst)| {
                let arr: &mut [i32; V12_MY_PILE_BAG_SLOTS] = dst.try_into().unwrap();
                encode_my_pile_bag_ids(&slot.game, arr);
            });
    }
    if let Some(ob) = out.opp_played_bag_ids.as_deref_mut() {
        debug_assert_eq!(ob.len(), envs.len() * V12_OPP_PLAYED_BAG_SLOTS);
        envs.par_iter()
            .zip(ob.par_chunks_exact_mut(V12_OPP_PLAYED_BAG_SLOTS))
            .for_each(|(slot, dst)| {
                let arr: &mut [i32; V12_OPP_PLAYED_BAG_SLOTS] = dst.try_into().unwrap();
                encode_opp_played_bag_ids(&slot.game, arr);
            });
    }
}

#[inline]
fn write_v9_optional_slices(envs: &[EnvSlot], out: &mut EnvStepSlices<'_>, include_finished: bool) {
    if let Some(md) = out.my_deck_ids.as_deref_mut() {
        debug_assert_eq!(md.len(), envs.len() * MY_DECK_SLOTS);
        envs.par_iter()
            .zip(md.par_chunks_exact_mut(MY_DECK_SLOTS))
            .for_each(|(slot, dst)| {
                let arr: &mut [i32; MY_DECK_SLOTS] = dst.try_into().unwrap();
                encode_my_deck_ids(&slot.game, arr);
            });
    }
    if let Some(nrs) = out.cur_nrs_packed.as_deref_mut() {
        debug_assert_eq!(nrs.len(), envs.len());
        envs.par_iter()
            .zip(nrs.par_iter_mut())
            .for_each(|(slot, dst)| {
                *dst = pack_nrs_u32(&slot.game.state, slot.first_ko_who);
            });
    }
    if include_finished {
        if let Some(fk) = out.finished_first_ko_who.as_deref_mut() {
            for (slot, dst) in envs.iter().zip(fk.iter_mut()) {
                *dst = slot.last_finished_ko_who;
            }
        }
        if let Some(fr) = out.finished_first_ko_round.as_deref_mut() {
            for (slot, dst) in envs.iter().zip(fr.iter_mut()) {
                *dst = slot.last_finished_ko_round;
            }
        }
        if let Some(fs) = out.finished_slice_id.as_deref_mut() {
            for (slot, dst) in envs.iter().zip(fs.iter_mut()) {
                *dst = slot.last_finished_slice_id;
            }
        }
    } else {
        if let Some(fk) = out.finished_first_ko_who.as_deref_mut() {
            fk.fill(255);
        }
        if let Some(fr) = out.finished_first_ko_round.as_deref_mut() {
            fr.fill(0);
        }
        if let Some(fs) = out.finished_slice_id.as_deref_mut() {
            fs.fill(255);
        }
    }
}

pub struct StepBatchOut {
    pub actor_obs: Vec<f32>,
    pub actor_obs_bf16: Vec<u8>,
    pub token_ids: Vec<i32>,
    pub char_equip_ids: Vec<i32>,
    pub my_deck_ids: Vec<i32>,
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
            my_deck_ids: vec![0; num_envs * MY_DECK_SLOTS],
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
    slice_id: u8,
    first_ko_who: u8,
    first_ko_round: u8,
    last_finished_ko_who: u8,
    last_finished_ko_round: u8,
    last_finished_slice_id: u8,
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
            8,
        );
        let legal_bits = advance_forced_states(&mut game);
        Self {
            game,
            seed_counter: seed,
            matchup_idx,
            legal_bits,
            focus_seat,
            slice_id: 255,
            first_ko_who: 255,
            first_ko_round: 0,
            last_finished_ko_who: 255,
            last_finished_ko_round: 0,
            last_finished_slice_id: 255,
        }
    }

    #[inline]
    fn update_first_ko(&mut self) {
        if self.first_ko_who != 255 {
            return;
        }
        let p0_ko = self.game.state.players[0]
            .characters
            .iter()
            .any(|c| !c.alive);
        let p1_ko = self.game.state.players[1]
            .characters
            .iter()
            .any(|c| !c.alive);
        match (p0_ko, p1_ko) {
            (true, false) => {
                self.first_ko_who = 0;
                self.first_ko_round = self.game.state.round.min(255) as u8;
            }
            (false, true) => {
                self.first_ko_who = 1;
                self.first_ko_round = self.game.state.round.min(255) as u8;
            }
            (true, true) => {
                self.first_ko_who = 2;
                self.first_ko_round = self.game.state.round.min(255) as u8;
            }
            (false, false) => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        nums: &FastOpNums,
        pool: &DeckPool,
        mix_random: f32,
        mutate_ratio: f32,
        focus_pool: Option<&DeckPool>,
        focus_ratio: f32,
        v9_cfg: Option<&V9CurriculumConfig>,
        roll_dice_count: u8,
    ) {
        self.seed_counter = self.seed_counter.wrapping_add(7919);
        self.matchup_idx = self.matchup_idx.wrapping_add(1);
        let (mut game, focus_seat, slice_id) = if let Some(cfg) = v9_cfg {
            spawn_match_v9(
                self.seed_counter,
                self.matchup_idx,
                pool,
                focus_pool,
                cfg,
                roll_dice_count,
                mutate_ratio,
            )
        } else {
            let (g, fs) = spawn_match(
                self.seed_counter,
                self.matchup_idx,
                pool,
                mix_random,
                mutate_ratio,
                focus_pool,
                focus_ratio,
                roll_dice_count,
            );
            (g, fs, 255)
        };
        game.state.config.roll_dice_count = roll_dice_count;
        self.game = game;
        self.focus_seat = focus_seat;
        self.slice_id = slice_id;
        self.first_ko_who = 255;
        self.first_ko_round = 0;
        self.legal_bits = advance_forced_states_with_nums(&mut self.game, nums);
    }
}

/// Auto-step any forced 1-action states (e.g., 1 alive standby on ChooseActive or 0-dice DeclareEnd)
/// where a policy has zero entropy and zero gradient, returning the `u128` legal mask of the first
/// non-trivial decision state (or 0 if terminal).
#[inline]
fn advance_forced_states(game: &mut GameV2) -> u128 {
    advance_forced_states_with_nums(game, &DEFAULT_FAST_OP_NUMS)
}

#[inline]
fn advance_forced_states_with_nums(game: &mut GameV2, nums: &FastOpNums) -> u128 {
    for _ in 0..16 {
        if game.state.is_terminal() {
            return 0;
        }
        let bits = game.legal_action_bits_with_nums(&REGISTRY_V2, nums);
        if bits.count_ones() != 1 {
            return bits;
        }
        let only_idx = bits.trailing_zeros() as usize;
        if let Some(act) = Action::from_index(only_idx, game.state.waiting.is_choose_active()) {
            game.step_rl_with_nums(&REGISTRY_V2, nums, act);
        } else {
            return bits;
        }
    }
    if game.state.is_terminal() {
        0
    } else {
        game.legal_action_bits_with_nums(&REGISTRY_V2, nums)
    }
}

#[inline]
const fn clamp_minstd_seed(raw: u32) -> u32 {
    (raw % 2_147_483_646) + 1
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn spawn_match(
    seed: u32,
    matchup_idx: usize,
    pool: &DeckPool,
    mix_random: f32,
    mutate_ratio: f32,
    focus_pool: Option<&DeckPool>,
    focus_ratio: f32,
    roll_dice_count: u8,
) -> (GameV2, u8) {
    let mut rng = MinStdRng::new(clamp_minstd_seed(
        seed.wrapping_mul(1_664_525)
            .wrapping_add((matchup_idx as u32).wrapping_mul(1_013_904_223)),
    ));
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
        GameConfigV2 {
            roll_dice_count,
            ..GameConfigV2::default()
        },
        clamp_minstd_seed(seed),
    )
    .expect("valid deck pool");
    (game, focus_seat)
}

#[inline]
fn spawn_match_v9(
    seed: u32,
    matchup_idx: usize,
    pool: &DeckPool,
    focus_pool: Option<&DeckPool>,
    cfg: &V9CurriculumConfig,
    roll_dice_count: u8,
    mutate_ratio: f32,
) -> (GameV2, u8, u8) {
    let mut rng = MinStdRng::new(clamp_minstd_seed(
        seed.wrapping_mul(1_664_525)
            .wrapping_add((matchup_idx as u32).wrapping_mul(1_013_904_223)),
    ));
    let u = rng.next_u32() as f32 / 2_147_483_647.0;
    let slice_id = if u < cfg.slice_cdf[0] {
        0u8
    } else if u < cfg.slice_cdf[1] {
        1u8
    } else if u < cfg.slice_cdf[2] {
        2u8
    } else {
        3u8
    };
    let eff_mutate = if mutate_ratio.is_finite() {
        mutate_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let maybe_mutate = |d: &OwnedDeckSpec, r: &mut MinStdRng| {
        if eff_mutate > 0.0
            && (eff_mutate >= 1.0 || (r.next_u32() as f32 / 2_147_483_647.0) < eff_mutate)
        {
            let m = mutate_deck(&REGISTRY_V2, d, r);
            (m.characters, m.cards)
        } else {
            (d.characters, d.cards)
        }
    };

    let (c0, k0, c1, k1, focus_seat) = match slice_id {
        0 => {
            // Slice 0: Sharp-vs-Sharp (optional exact-30 mirror; otherwise 50% clean / 50% mutate_deck_tech(2..4))
            // Gate the RNG draw behind `> 0.0` so `sharp_mirror_prob == 0.0` stays bit-identical to Stage-1.
            // Intentionally unaffected by `mutate_ratio` so sharp decks keep their configured distribution.
            if cfg.sharp_mirror_prob >= 1.0
                || (cfg.sharp_mirror_prob > 0.0
                    && (rng.next_u32() as f32 / 2_147_483_647.0) < cfg.sharp_mirror_prob)
            {
                let d = cfg.sharp_pool.sample(&mut rng);
                (d.characters, d.cards, d.characters, d.cards, 255)
            } else {
                let sample_sharp = |r: &mut MinStdRng| {
                    let d = cfg.sharp_pool.sample(r);
                    if (r.next_u32() & 1) == 0 {
                        (d.characters, d.cards)
                    } else {
                        let m = mutate_deck_tech(&REGISTRY_V2, d, r, 2, 4);
                        (m.characters, m.cards)
                    }
                };
                let (a_c, a_k) = sample_sharp(&mut rng);
                let (b_c, b_k) = sample_sharp(&mut rng);
                (a_c, a_k, b_c, b_k, 255)
            }
        }
        1 => {
            // Slice 1: SynthDeckV2-vs-SynthDeckV2 same tier (25% exact-30 mirror, 75% intra-tier),
            // or SynthDeckV2-vs-Sharp with probability `cross_slice_sharp_prob` (0.0 skips RNG draw).
            // Intentionally unaffected by `mutate_ratio` so exact mirrors remain intact.
            let tier = match rng.next_bound(4) {
                0 => SynthTier::Tempo,
                1 => SynthTier::Midrange,
                2 => SynthTier::Control,
                _ => SynthTier::Brew,
            };
            let (a_c, a_k) = generate_synth_deck_v2(&mut rng, tier);
            if cfg.cross_slice_sharp_prob >= 1.0
                || (cfg.cross_slice_sharp_prob > 0.0
                    && (rng.next_u32() as f32 / 2_147_483_647.0) < cfg.cross_slice_sharp_prob)
            {
                let sd = cfg.sharp_pool.sample(&mut rng);
                if (rng.next_u32() & 1) == 0 {
                    (a_c, a_k, sd.characters, sd.cards, 255)
                } else {
                    (sd.characters, sd.cards, a_c, a_k, 255)
                }
            } else if rng.next_bound(4) == 0 {
                (a_c, a_k, a_c, a_k, 255)
            } else {
                let (b_c, b_k) = generate_synth_deck_v2(&mut rng, tier);
                (a_c, a_k, b_c, b_k, 255)
            }
        }
        2 => {
            // Slice 2: Universal same weight-quantile band (apply `mutate_deck` with prob `mutate_ratio`),
            // or Universal-vs-Sharp with probability `cross_slice_sharp_prob` (0.0 skips RNG draw).
            let band = rng.next_bound(4);
            let da = cfg.sample_band(pool, band, &mut rng);
            if cfg.cross_slice_sharp_prob >= 1.0
                || (cfg.cross_slice_sharp_prob > 0.0
                    && (rng.next_u32() as f32 / 2_147_483_647.0) < cfg.cross_slice_sharp_prob)
            {
                let sd = cfg.sharp_pool.sample(&mut rng);
                let (a_c, a_k) = maybe_mutate(da, &mut rng);
                if (rng.next_u32() & 1) == 0 {
                    (a_c, a_k, sd.characters, sd.cards, 255)
                } else {
                    (sd.characters, sd.cards, a_c, a_k, 255)
                }
            } else {
                let db = cfg.sample_band(pool, band, &mut rng);
                let (a_c, a_k) = maybe_mutate(da, &mut rng);
                let (b_c, b_k) = maybe_mutate(db, &mut rng);
                (a_c, a_k, b_c, b_k, 255)
            }
        }
        _ => {
            // Slice 3: Focus/Cross (keep focus/sharp deck unmutated; mutate general opponent with `mutate_ratio`).
            if let Some(fp) = focus_pool {
                let fs = (rng.next_u32() & 1) as u8;
                let fd = fp.sample(&mut rng);
                let od = pool.sample(&mut rng);
                let (oc, ok) = maybe_mutate(od, &mut rng);
                if fs == 0 {
                    (fd.characters, fd.cards, oc, ok, 0)
                } else {
                    (oc, ok, fd.characters, fd.cards, 1)
                }
            } else {
                let sd = cfg.sharp_pool.sample(&mut rng);
                let od = pool.sample(&mut rng);
                let sharp_is_p0 = (rng.next_u32() & 1) == 0;
                let (oc, ok) = maybe_mutate(od, &mut rng);
                if sharp_is_p0 {
                    (sd.characters, sd.cards, oc, ok, 255)
                } else {
                    (oc, ok, sd.characters, sd.cards, 255)
                }
            }
        }
    };

    let game = GameV2::new_game(
        &REGISTRY_V2,
        c0,
        &k0,
        c1,
        &k1,
        GameConfigV2 {
            roll_dice_count,
            ..GameConfigV2::default()
        },
        clamp_minstd_seed(seed),
    )
    .expect("valid v9 curriculum deck");
    (game, focus_seat, slice_id)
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

const OPP_DECK_PRESENT_OFFSET: usize = GLOBAL_FEAT_DIM + OPP_DECK_TOK_IDX * TOKEN_FEAT_DIM;
const V12_OPP_DECK_PRESENT_OFFSET: usize =
    V12_GLOBAL_FEAT_DIM + V12_OPP_DECK_TOK_IDX * V12_TOKEN_FEAT_DIM;

thread_local! {
    static EXPAND_SCRATCH: std::cell::RefCell<Option<Box<GameV2>>> = const { std::cell::RefCell::new(None) };
}

enum ProbeStepResult {
    Pad,
    Terminal { winner: u8 },
    Live { legal_bits: u128 },
}

#[inline]
fn step_probe_action(
    scratch: &mut GameV2,
    nums: &FastOpNums,
    legal_bits: u128,
    act_raw: i64,
) -> ProbeStepResult {
    if act_raw < 0 || scratch.state.is_terminal() {
        return ProbeStepResult::Pad;
    }
    let act_idx = act_raw as usize;
    if act_idx >= ACTION_SPACE_SIZE || ((legal_bits >> act_idx) & 1) == 0 {
        return ProbeStepResult::Pad;
    }
    let is_choose = scratch.state.waiting.is_choose_active();
    let Some(action) = Action::from_index(act_idx, is_choose) else {
        return ProbeStepResult::Pad;
    };
    let mut outcome = scratch.step_rl_with_nums(&REGISTRY_V2, nums, action);
    if !outcome.terminal {
        let next_bits = advance_forced_states_with_nums(scratch, nums);
        if scratch.state.is_terminal() {
            outcome.terminal = true;
            outcome.winner = scratch.state.winner;
        } else if scratch.state.step_count >= 512 {
            outcome.terminal = true;
            outcome.winner = 255;
        } else {
            return ProbeStepResult::Live {
                legal_bits: next_bits,
            };
        }
    }
    ProbeStepResult::Terminal {
        winner: outcome.winner,
    }
}

#[inline]
fn fill_dummy_bf16(
    schema_version: u8,
    a_dst: &mut [u16],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [u16],
    m_out: &mut [f32],
) {
    a_dst.fill(0);
    let opp_off = if schema_version == V12_SCHEMA_VERSION {
        V12_OPP_DECK_PRESENT_OFFSET
    } else {
        OPP_DECK_PRESENT_OFFSET
    };
    a_dst[opp_off] = f32_to_bf16_bits(1.0);
    t_out.fill(0);
    eq_out.fill(0);
    c_dst.fill(0);
    m_out.fill(0.0);
    m_out[0] = 1.0;
}

#[inline]
fn fill_dummy_f32(
    schema_version: u8,
    a_dst: &mut [f32],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [f32],
    m_out: &mut [f32],
) {
    a_dst.fill(0.0);
    let opp_off = if schema_version == V12_SCHEMA_VERSION {
        V12_OPP_DECK_PRESENT_OFFSET
    } else {
        OPP_DECK_PRESENT_OFFSET
    };
    a_dst[opp_off] = 1.0;
    t_out.fill(0);
    eq_out.fill(0);
    c_dst.fill(0.0);
    m_out.fill(0.0);
    m_out[0] = 1.0;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_game_bf16(
    schema_version: u8,
    game: &GameV2,
    legal_bits: u128,
    a_dst: &mut [u16],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [u16],
    m_out: &mut [f32],
) {
    if schema_version == V12_SCHEMA_VERSION {
        let mut a_tmp = [0.0f32; V12_ACTOR_OBS_DIM];
        let mut c_tmp = [0.0f32; V12_PRIVILEGED_DIM];
        let _ = encode_observation_f32_mask_with_bits_v12(
            &REGISTRY_V2,
            game,
            legal_bits,
            &mut a_tmp,
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            &mut c_tmp,
            m_out.try_into().unwrap(),
        );
        pack_f32_to_bf16_u16(&c_tmp, c_dst);
        pack_f32_to_bf16_u16(&a_tmp, a_dst);
        return;
    }
    let mut a_tmp = [0.0f32; ACTOR_OBS_DIM];
    if schema_version == V10_SCHEMA_VERSION {
        let mut c_tmp = [0.0f32; V10_PRIVILEGED_DIM];
        let _ = encode_observation_f32_mask_with_bits_v10(
            &REGISTRY_V2,
            game,
            legal_bits,
            &mut a_tmp,
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            &mut c_tmp,
            m_out.try_into().unwrap(),
        );
        pack_f32_to_bf16_u16(&c_tmp, c_dst);
    } else {
        let mut c_tmp = [0.0f32; PRIVILEGED_DIM];
        let _ = retaim_core::encoder::encode_observation_f32_mask_with_bits(
            &REGISTRY_V2,
            game,
            legal_bits,
            &mut a_tmp,
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            &mut c_tmp,
            m_out.try_into().unwrap(),
        );
        pack_f32_to_bf16_u16(&c_tmp, c_dst);
    }
    pack_f32_to_bf16_u16(&a_tmp, a_dst);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_game_f32(
    schema_version: u8,
    game: &GameV2,
    legal_bits: u128,
    a_dst: &mut [f32],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [f32],
    m_out: &mut [f32],
) {
    if schema_version == V12_SCHEMA_VERSION {
        let _ = encode_observation_f32_mask_with_bits_v12(
            &REGISTRY_V2,
            game,
            legal_bits,
            a_dst.try_into().unwrap(),
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            c_dst.try_into().unwrap(),
            m_out.try_into().unwrap(),
        );
    } else if schema_version == V10_SCHEMA_VERSION {
        let _ = encode_observation_f32_mask_with_bits_v10(
            &REGISTRY_V2,
            game,
            legal_bits,
            a_dst.try_into().unwrap(),
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            c_dst.try_into().unwrap(),
            m_out.try_into().unwrap(),
        );
    } else {
        let _ = retaim_core::encoder::encode_observation_f32_mask_with_bits(
            &REGISTRY_V2,
            game,
            legal_bits,
            a_dst.try_into().unwrap(),
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            c_dst.try_into().unwrap(),
            m_out.try_into().unwrap(),
        );
    }
}

#[inline]
fn encode_slot_bf16(
    schema_version: u8,
    slot: &mut EnvSlot,
    a_dst: &mut [u16],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [u16],
    m_out: &mut [f32],
) {
    if schema_version == V12_SCHEMA_VERSION {
        let mut a_tmp = [0.0f32; V12_ACTOR_OBS_DIM];
        let mut c_tmp = [0.0f32; V12_PRIVILEGED_DIM];
        slot.legal_bits = encode_observation_f32_mask_with_bits_v12(
            &REGISTRY_V2,
            &slot.game,
            slot.legal_bits,
            &mut a_tmp,
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            &mut c_tmp,
            m_out.try_into().unwrap(),
        );
        pack_f32_to_bf16_u16(&c_tmp, c_dst);
        pack_f32_to_bf16_u16(&a_tmp, a_dst);
        return;
    }
    let mut a_tmp = [0.0f32; ACTOR_OBS_DIM];
    if schema_version == V10_SCHEMA_VERSION {
        let mut c_tmp = [0.0f32; V10_PRIVILEGED_DIM];
        slot.legal_bits = encode_observation_f32_mask_with_bits_v10(
            &REGISTRY_V2,
            &slot.game,
            slot.legal_bits,
            &mut a_tmp,
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            &mut c_tmp,
            m_out.try_into().unwrap(),
        );
        pack_f32_to_bf16_u16(&c_tmp, c_dst);
    } else {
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
        pack_f32_to_bf16_u16(&c_tmp, c_dst);
    }
    pack_f32_to_bf16_u16(&a_tmp, a_dst);
}

#[inline]
fn encode_slot_f32(
    schema_version: u8,
    slot: &mut EnvSlot,
    a_dst: &mut [f32],
    t_out: &mut [i32],
    eq_out: &mut [i32],
    c_dst: &mut [f32],
    m_out: &mut [f32],
) {
    if schema_version == V12_SCHEMA_VERSION {
        slot.legal_bits = encode_observation_f32_mask_with_bits_v12(
            &REGISTRY_V2,
            &slot.game,
            slot.legal_bits,
            a_dst.try_into().unwrap(),
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            c_dst.try_into().unwrap(),
            m_out.try_into().unwrap(),
        );
    } else if schema_version == V10_SCHEMA_VERSION {
        slot.legal_bits = encode_observation_f32_mask_with_bits_v10(
            &REGISTRY_V2,
            &slot.game,
            slot.legal_bits,
            a_dst.try_into().unwrap(),
            t_out.try_into().unwrap(),
            eq_out.try_into().unwrap(),
            c_dst.try_into().unwrap(),
            m_out.try_into().unwrap(),
        );
    } else {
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
    fast_op_nums: Box<FastOpNums>,
    deck_sampling: DeckSamplingConfig,
    v9_curriculum: Option<V9CurriculumConfig>,
    lethal_capture_cap: usize,
    lethal_ring: Vec<LethalCandidate>,
    lethal_seen_total: u64,
    lethal_rng: MinStdRng,
    schema_version: u8,
    roll_dice_count: u8,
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
            fast_op_nums: Box::new(DEFAULT_FAST_OP_NUMS),
            deck_sampling: DeckSamplingConfig::default(),
            v9_curriculum: None,
            lethal_capture_cap: 0,
            lethal_ring: Vec::new(),
            lethal_seen_total: 0,
            lethal_rng: MinStdRng::new(seed.wrapping_add(0x51A7).max(1)),
            schema_version: 9,
            roll_dice_count: 8,
        }
    }

    /// Set initial dice rolled per round (`1..=16`, default `8`).
    /// Call before stepping (or outside `PhaseKind::Roll`) so already-rolled dice pools
    /// stay consistent with the encoder and determinizer.
    #[inline]
    pub fn set_roll_dice_count(&mut self, count: u8) -> Result<(), String> {
        if !(1..=16).contains(&count) {
            return Err(format!("invalid roll_dice_count {count} (expected 1..=16)"));
        }
        self.roll_dice_count = count;
        for slot in &mut self.envs {
            slot.game.state.config.roll_dice_count = count;
        }
        Ok(())
    }

    #[inline]
    pub fn roll_dice_count(&self) -> u8 {
        self.roll_dice_count
    }

    #[inline]
    pub fn set_schema_version(&mut self, version: u8) -> Result<(), String> {
        if version != 9 && version != V10_SCHEMA_VERSION && version != V12_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {version} (expected 9, 10, or 12)"
            ));
        }
        self.schema_version = version;
        Ok(())
    }

    #[inline]
    pub fn schema_version(&self) -> u8 {
        self.schema_version
    }

    #[inline]
    pub fn priv_dim(&self) -> usize {
        match self.schema_version {
            V10_SCHEMA_VERSION => V10_PRIVILEGED_DIM,
            V12_SCHEMA_VERSION => V12_PRIVILEGED_DIM,
            _ => PRIVILEGED_DIM,
        }
    }

    #[inline]
    pub fn actor_obs_dim(&self) -> usize {
        if self.schema_version == V12_SCHEMA_VERSION {
            V12_ACTOR_OBS_DIM
        } else {
            ACTOR_OBS_DIM
        }
    }

    #[inline]
    pub fn num_entity_tokens(&self) -> usize {
        if self.schema_version == V12_SCHEMA_VERSION {
            V12_NUM_ENTITY_TOKENS
        } else {
            NUM_ENTITY_TOKENS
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
            fast_op_nums: Box::new(DEFAULT_FAST_OP_NUMS),
            deck_sampling: DeckSamplingConfig::default(),
            v9_curriculum: None,
            lethal_capture_cap: 0,
            lethal_ring: Vec::new(),
            lethal_seen_total: 0,
            lethal_rng: MinStdRng::new(seed.wrapping_add(0x51A7).max(1)),
            schema_version: 9,
            roll_dice_count: 8,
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
                let mut rng = MinStdRng::new(clamp_minstd_seed(
                    pair_seed
                        .wrapping_mul(1_664_525)
                        .wrapping_add((pair_id as u32).wrapping_mul(1_013_904_223)),
                ));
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
                    clamp_minstd_seed(pair_seed),
                )
                .expect("valid focus eval deck pool");
                let legal_bits = advance_forced_states(&mut game);
                EnvSlot {
                    game,
                    seed_counter: pair_seed,
                    matchup_idx: pair_id,
                    legal_bits,
                    focus_seat: model_seat,
                    slice_id: 255,
                    first_ko_who: 255,
                    first_ko_round: 0,
                    last_finished_ko_who: 255,
                    last_finished_ko_round: 0,
                    last_finished_slice_id: 255,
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
            fast_op_nums: Box::new(DEFAULT_FAST_OP_NUMS),
            deck_sampling: DeckSamplingConfig::default(),
            v9_curriculum: None,
            lethal_capture_cap: 0,
            lethal_ring: Vec::new(),
            lethal_seen_total: 0,
            lethal_rng: MinStdRng::new(seed.wrapping_add(0x51A7).max(1)),
            schema_version: 9,
            roll_dice_count: 8,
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

    /// Enable the 4-slice balanced v9 curriculum and immediately re-spawn all slots under it.
    pub fn configure_v9_curriculum(
        &mut self,
        sharp_pool: Option<DeckPool>,
        slice_probs: Option<[f32; 4]>,
    ) {
        self.configure_v9_curriculum_with_mirror(sharp_pool, slice_probs, 0.0);
    }

    /// Configure Stage-1 deck de-skewing (`12.2b`).
    /// Default values (`1.0, false, 0.0`) preserve exact legacy sampling bit-for-bit.
    pub fn configure_deck_deskew(
        &mut self,
        deck_temp_alpha: f32,
        min_char_card_floor: bool,
        cross_slice_sharp_prob: f32,
    ) -> Result<(), String> {
        if !deck_temp_alpha.is_finite() || deck_temp_alpha < 0.0 {
            return Err(format!(
                "invalid deck_temp_alpha {deck_temp_alpha}: must be finite and >= 0.0"
            ));
        }
        if !cross_slice_sharp_prob.is_finite() || !(0.0..=1.0).contains(&cross_slice_sharp_prob) {
            return Err(format!(
                "invalid cross_slice_sharp_prob {cross_slice_sharp_prob}: must be finite and in [0.0, 1.0]"
            ));
        }
        let cfg = DeckSamplingConfig {
            deck_temp_alpha,
            min_char_card_floor,
            cross_slice_sharp_prob,
        };
        self.deck_sampling = cfg;
        self.deck_pool.set_sampling_config(cfg);
        if let Some(ref mut v9) = self.v9_curriculum {
            v9.apply_deskew(&self.deck_pool, cfg);
        }
        Ok(())
    }

    /// Return Kish's Effective Sample Size of the active deck pool under `deck_sampling`.
    #[inline]
    pub fn deck_pool_ess(&self) -> f32 {
        self.deck_pool.effective_sample_size()
    }

    /// Enable the 4-slice balanced v9 curriculum with an optional exact-30 mirror probability in Slice 0.
    pub fn configure_v9_curriculum_with_mirror(
        &mut self,
        sharp_pool: Option<DeckPool>,
        slice_probs: Option<[f32; 4]>,
        sharp_mirror_prob: f32,
    ) {
        let sp = sharp_pool.unwrap_or_else(DeckPool::builtin_meta);
        let probs = slice_probs.unwrap_or([0.25, 0.20, 0.40, 0.15]);
        let mut cfg =
            V9CurriculumConfig::build_with_mirror(&self.deck_pool, sp, probs, sharp_mirror_prob);
        if self.deck_sampling != DeckSamplingConfig::default() {
            cfg.apply_deskew(&self.deck_pool, self.deck_sampling);
        }
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;
        let nums = &*self.fast_op_nums;
        let roll_dice = self.roll_dice_count;
        self.envs.par_iter_mut().for_each(|slot| {
            slot.reset(
                nums,
                pool,
                mix,
                mutate,
                focus_pool,
                focus_ratio,
                Some(&cfg),
                roll_dice,
            );
        });
        self.v9_curriculum = Some(cfg);
    }

    /// Configure opt-in capture ring capacity for idle-CPU 9-ply lethal mining (`0` disables & clears).
    pub fn enable_lethal_capture(&mut self, cap: usize) {
        self.lethal_capture_cap = cap;
        if cap == 0 {
            self.lethal_ring.clear();
            self.lethal_seen_total = 0;
        }
    }

    /// Drain all captured lethal-mining candidates since the previous call.
    pub fn take_lethal_candidates(&mut self) -> Vec<LethalCandidate> {
        self.lethal_seen_total = 0;
        std::mem::take(&mut self.lethal_ring)
    }

    /// Replace the lifted `FastOpNums` scalar override table and refresh all slots' `legal_bits`.
    pub fn set_fast_op_nums(&mut self, values: &[i32]) -> Result<(), String> {
        if values.len() != FAST_OP_NUMS_LEN {
            return Err(format!(
                "expected {FAST_OP_NUMS_LEN} FastOpNums entries, got {}",
                values.len()
            ));
        }
        self.fast_op_nums.copy_from_slice(values);
        let nums = &*self.fast_op_nums;
        for slot in &mut self.envs {
            slot.legal_bits = slot.game.legal_action_bits_with_nums(&REGISTRY_V2, nums);
        }
        Ok(())
    }

    /// Atomically patch selected `(slot_idx, value)` entries in `fast_op_nums` and refresh `legal_bits`.
    pub fn patch_fast_op_nums(&mut self, patches: &[(usize, i32)]) -> Result<(), String> {
        for &(idx, _) in patches {
            if idx >= FAST_OP_NUMS_LEN {
                return Err(format!(
                    "FastOpNums patch index {idx} out of range (len={FAST_OP_NUMS_LEN})"
                ));
            }
        }
        for &(idx, val) in patches {
            self.fast_op_nums[idx] = val;
        }
        let nums = &*self.fast_op_nums;
        for slot in &mut self.envs {
            slot.legal_bits = slot.game.legal_action_bits_with_nums(&REGISTRY_V2, nums);
        }
        Ok(())
    }

    /// Reset `fast_op_nums` back to `DEFAULT_FAST_OP_NUMS` and refresh all slots' `legal_bits`.
    pub fn reset_fast_op_nums(&mut self) {
        *self.fast_op_nums = DEFAULT_FAST_OP_NUMS;
        let nums = &*self.fast_op_nums;
        for slot in &mut self.envs {
            slot.legal_bits = slot.game.legal_action_bits_with_nums(&REGISTRY_V2, nums);
        }
    }

    #[inline]
    pub fn phase_tag(&self, env_idx: usize) -> u8 {
        self.envs[env_idx].game.state.phase as u8
    }

    /// Encode current state of all environments directly into caller-owned slices.
    pub fn encode_all_into_slices(&mut self, out: &mut EnvStepSlices<'_>) {
        let len = self.envs.len();
        let sv = self.schema_version;
        let priv_dim = self.priv_dim();
        let obs_dim = self.actor_obs_dim();
        let tok_dim = self.num_entity_tokens();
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
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                            encode_slot_bf16(sv, slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
            ObsOutSlices::F32 {
                actor_obs,
                critic_priv,
            } => {
                self.envs
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                            encode_slot_f32(sv, slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
        }
        if let Some(oh) = out.opp_hand_ids.as_deref_mut() {
            write_opp_hand_range(&self.envs, oh);
        }
        write_v9_optional_slices(&self.envs, out, false);
        write_v12_bag_slices(&self.envs, out);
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
        let nums = &*self.fast_op_nums;
        let v9_cfg = self.v9_curriculum.as_ref();
        let sv = self.schema_version;
        let roll_dice = self.roll_dice_count;
        let priv_dim = self.priv_dim();
        let obs_dim = self.actor_obs_dim();
        let tok_dim = self.num_entity_tokens();

        let range_fin = range.clone();
        let mut range_c = range.clone();
        match &mut out.obs {
            ObsOutSlices::Bf16 {
                actor_obs,
                critic_priv,
            } => {
                self.envs[range]
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                            slot.reset(
                                nums,
                                pool,
                                mix,
                                mutate,
                                focus_pool,
                                focus_ratio,
                                v9_cfg,
                                roll_dice,
                            );
                            *actor_out = slot.game.state.current_actor().unwrap_or(0);
                            *cr = slot.game.state.round;
                            *chp = calc_hp_diff(&slot.game.state)[0];
                            *cal = calc_char_alive_bits(&slot.game.state);
                            encode_slot_bf16(sv, slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
            ObsOutSlices::F32 {
                actor_obs,
                critic_priv,
            } => {
                self.envs[range]
                    .par_iter_mut()
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                            slot.reset(
                                nums,
                                pool,
                                mix,
                                mutate,
                                focus_pool,
                                focus_ratio,
                                v9_cfg,
                                roll_dice,
                            );
                            *actor_out = slot.game.state.current_actor().unwrap_or(0);
                            *cr = slot.game.state.round;
                            *chp = calc_hp_diff(&slot.game.state)[0];
                            *cal = calc_char_alive_bits(&slot.game.state);
                            encode_slot_f32(sv, slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
        }
        if let Some(oh) = out.opp_hand_ids.as_deref_mut() {
            let r = core::mem::take(&mut range_c);
            write_opp_hand_range(&self.envs[r], oh);
        }
        write_v9_optional_slices(&self.envs[range_fin.clone()], out, false);
        write_v12_bag_slices(&self.envs[range_fin], out);
    }

    /// Step a sub-range of environments directly into caller-owned slices (zero heap alloc,
    /// L1d-stack BF16 packing when `ObsOutSlices::Bf16` is used).
    pub fn step_range_into_slices(
        &mut self,
        range: std::ops::Range<usize>,
        actions: &[usize],
        out: &mut EnvStepSlices<'_>,
    ) {
        self.step_range_into_slices_with_argmax(range, actions, None, out);
    }

    /// Step a sub-range of environments into caller-owned slices, optionally capturing promising
    /// late-game decision states alongside `model_argmax` for idle-CPU 9-ply lethal mining.
    pub fn step_range_into_slices_with_argmax(
        &mut self,
        range: std::ops::Range<usize>,
        actions: &[usize],
        model_argmax: Option<&[i32]>,
        out: &mut EnvStepSlices<'_>,
    ) {
        assert_eq!(actions.len(), range.len());
        assert_eq!(out.next_actors.len(), range.len());
        if let Some(am) = model_argmax {
            assert_eq!(am.len(), range.len());
        }
        if self.lethal_capture_cap > 0 {
            for (i, slot) in self.envs[range.clone()].iter().enumerate() {
                // Skip frozen PFSP opponent turns (`am < 0`) so BC targets strictly reflect learner misses.
                let am = model_argmax.map_or(actions[i] as i32, |s| s[i]);
                if am < 0 {
                    continue;
                }
                if !matches!(slot.game.state.waiting, WaitingV2::Action { .. })
                    || slot.legal_bits.count_ones() < 2
                    || slot.game.state.round < 2
                {
                    continue;
                }
                let actor = slot.game.state.current_actor().unwrap_or(0) & 1;
                let opp = usize::from(actor ^ 1);
                let mut opp_alive = 0usize;
                let mut opp_total_hp = 0i32;
                for ch in &slot.game.state.players[opp].characters {
                    if ch.alive {
                        opp_alive += 1;
                        opp_total_hp += ch.hp.max(0);
                    }
                }
                if opp_alive == 1 || opp_total_hp <= 14 {
                    self.lethal_seen_total = self.lethal_seen_total.saturating_add(1);
                    if self.lethal_ring.len() < self.lethal_capture_cap {
                        self.lethal_ring.push(LethalCandidate {
                            game: Box::new(slot.game),
                            legal_bits: slot.legal_bits,
                            model_argmax: am,
                        });
                    } else {
                        let j = (self.lethal_rng.next_u32() as u64) % self.lethal_seen_total;
                        if (j as usize) < self.lethal_capture_cap {
                            self.lethal_ring[j as usize] = LethalCandidate {
                                game: Box::new(slot.game),
                                legal_bits: slot.legal_bits,
                                model_argmax: am,
                            };
                        }
                    }
                }
            }
        }
        let oh_range = range.clone();
        let fin_range = range.clone();
        let shaping = self.hp_shaping;
        let gamma = self.gamma;
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;
        let nums = &*self.fast_op_nums;
        let v9_cfg = self.v9_curriculum.as_ref();
        let sv = self.schema_version;
        let roll_dice = self.roll_dice_count;
        let priv_dim = self.priv_dim();
        let obs_dim = self.actor_obs_dim();
        let tok_dim = self.num_entity_tokens();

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

            let mut outcome = slot.game.step_rl_with_nums(&REGISTRY_V2, nums, action);
            if !outcome.terminal {
                slot.legal_bits = advance_forced_states_with_nums(&mut slot.game, nums);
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
            slot.update_first_ko();

            if outcome.terminal {
                *done = 1;
                *win_out = outcome.winner;
                *fin_round = slot.game.state.round;
                *fin_focus = slot.focus_seat;
                *fhp = calc_hp_diff(&slot.game.state)[0];
                *fal = calc_char_alive_bits(&slot.game.state);
                slot.last_finished_ko_who = slot.first_ko_who;
                slot.last_finished_ko_round = slot.first_ko_round;
                slot.last_finished_slice_id = slot.slice_id;
                let term_r = if outcome.winner == actor {
                    1.0
                } else if outcome.winner == (actor ^ 1) {
                    -1.0
                } else {
                    0.0
                };
                *rew = term_r - phi_t;
                slot.reset(
                    nums,
                    pool,
                    mix,
                    mutate,
                    focus_pool,
                    focus_ratio,
                    v9_cfg,
                    roll_dice,
                );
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
                slot.last_finished_ko_who = 255;
                slot.last_finished_ko_round = 0;
                slot.last_finished_slice_id = 255;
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
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                            encode_slot_bf16(sv, slot, a_out, t_out, eq_out, c_out, m_out);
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
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                            encode_slot_f32(sv, slot, a_out, t_out, eq_out, c_out, m_out);
                        },
                    );
            }
        }
        if let Some(oh) = out.opp_hand_ids.as_deref_mut() {
            write_opp_hand_range(&self.envs[oh_range], oh);
        }
        write_v9_optional_slices(&self.envs[fin_range.clone()], out, true);
        write_v12_bag_slices(&self.envs[fin_range], out);
    }

    /// Encode current state of all environments in-place without resetting (used after `paired_eval`).
    pub fn encode_all_into(&mut self, out: &mut StepBatchOut) {
        assert_eq!(
            self.schema_version, 9,
            "StepBatchOut methods only support schema_version=9; use *_into_slices for v10"
        );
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
            .zip(out.my_deck_ids.par_chunks_exact_mut(MY_DECK_SLOTS))
            .for_each(
                |(
                    (
                        (
                            (((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out), cr),
                            chp,
                        ),
                        cal,
                    ),
                    md_out,
                )| {
                    *actor_out = slot.game.state.current_actor().unwrap_or(0);
                    *cr = slot.game.state.round;
                    *chp = calc_hp_diff(&slot.game.state)[0];
                    *cal = calc_char_alive_bits(&slot.game.state);
                    slot.legal_bits = encode_observation_f32_mask_with_bits(
                        &REGISTRY_V2,
                        &slot.game,
                        slot.legal_bits,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        eq_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                    encode_my_deck_ids(&slot.game, md_out.try_into().unwrap());
                },
            );
        out.pack_bf16_if_enabled();
    }

    /// Reset a sub-range of environments in-place.
    pub fn reset_range_into(&mut self, range: std::ops::Range<usize>, out: &mut StepBatchOut) {
        assert_eq!(
            self.schema_version, 9,
            "StepBatchOut methods only support schema_version=9; use *_into_slices for v10"
        );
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
        let nums = &*self.fast_op_nums;
        let v9_cfg = self.v9_curriculum.as_ref();
        let roll_dice = self.roll_dice_count;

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
            .zip(out.my_deck_ids.par_chunks_exact_mut(MY_DECK_SLOTS))
            .for_each(
                |(
                    (
                        (
                            (((((((slot, a_out), t_out), eq_out), c_out), m_out), actor_out), cr),
                            chp,
                        ),
                        cal,
                    ),
                    md_out,
                )| {
                    slot.reset(
                        nums,
                        pool,
                        mix,
                        mutate,
                        focus_pool,
                        focus_ratio,
                        v9_cfg,
                        roll_dice,
                    );
                    *actor_out = slot.game.state.current_actor().unwrap_or(0);
                    *cr = slot.game.state.round;
                    *chp = calc_hp_diff(&slot.game.state)[0];
                    *cal = calc_char_alive_bits(&slot.game.state);
                    slot.legal_bits = encode_observation_f32_mask_with_bits(
                        &REGISTRY_V2,
                        &slot.game,
                        slot.legal_bits,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        eq_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                    encode_my_deck_ids(&slot.game, md_out.try_into().unwrap());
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
        assert_eq!(
            self.schema_version, 9,
            "StepBatchOut methods only support schema_version=9; use *_into_slices for v10"
        );
        debug_assert_eq!(actions.len(), range.len());
        debug_assert_eq!(out.next_actors.len(), range.len());
        let shaping = self.hp_shaping;
        let gamma = self.gamma;
        let pool = &self.deck_pool;
        let mix = self.mix_random;
        let mutate = self.mutate_ratio;
        let focus_pool = self.focus_pool.as_ref();
        let focus_ratio = self.focus_ratio;
        let nums = &*self.fast_op_nums;
        let v9_cfg = self.v9_curriculum.as_ref();
        let roll_dice = self.roll_dice_count;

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
            .zip(out.my_deck_ids.par_chunks_exact_mut(MY_DECK_SLOTS))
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
                    ),
                    md_out,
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

                    let mut outcome = slot.game.step_rl_with_nums(&REGISTRY_V2, nums, action);
                    if !outcome.terminal {
                        slot.legal_bits = advance_forced_states_with_nums(&mut slot.game, nums);
                        if slot.game.state.is_terminal() {
                            outcome.terminal = true;
                            outcome.winner = slot.game.state.winner;
                        }
                    }
                    slot.update_first_ko();

                    if outcome.terminal {
                        *done = true;
                        *win_out = outcome.winner;
                        *fin_round = slot.game.state.round;
                        *fin_focus = slot.focus_seat;
                        *fhp = calc_hp_diff(&slot.game.state)[0];
                        *fal = calc_char_alive_bits(&slot.game.state);
                        slot.last_finished_ko_who = slot.first_ko_who;
                        slot.last_finished_ko_round = slot.first_ko_round;
                        slot.last_finished_slice_id = slot.slice_id;
                        let term_r = if outcome.winner == actor {
                            1.0
                        } else if outcome.winner == (actor ^ 1) {
                            -1.0
                        } else {
                            0.0
                        };
                        // Phi(s_term) = 0 -> F_t = 0 - Phi(s_t)
                        *rew = term_r - phi_t;
                        slot.reset(
                            nums,
                            pool,
                            mix,
                            mutate,
                            focus_pool,
                            focus_ratio,
                            v9_cfg,
                            roll_dice,
                        );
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
                    slot.legal_bits = encode_observation_f32_mask_with_bits(
                        &REGISTRY_V2,
                        &slot.game,
                        slot.legal_bits,
                        a_out.try_into().unwrap(),
                        t_out.try_into().unwrap(),
                        eq_out.try_into().unwrap(),
                        c_out.try_into().unwrap(),
                        m_out.try_into().unwrap(),
                    );
                    encode_my_deck_ids(&slot.game, md_out.try_into().unwrap());
                },
            );
        out.pack_bf16_if_enabled();
    }

    /// Step all environments in parallel in-place into `out` (zero heap allocations per step).
    pub fn step_batch_into(&mut self, actions: &[usize], out: &mut StepBatchOut) {
        self.step_range_into(0..self.envs.len(), actions, out);
    }

    /// Pure non-mutating Rayon batched top-K lookahead probe into caller-owned slices.
    ///
    /// For each `(r, j)` with `r in 0..num_roots` and `j in 0..k`, clones `self.envs[r]` into a
    /// thread-local scratch `GameV2` via `GameV2::clone_into` (zero per-call heap allocations),
    /// steps `actions_i64[r * k + j]`, and encodes the resulting child state into slot `r * k + j`.
    /// - Pad / illegal actions (`< 0` or not in `legal_bits`) set `dones = 2` and safe dummy tensors.
    /// - Terminal children set `dones = 1`, `winners = outcome.winner`, and `rewards = ±1/0` from
    ///   the root actor's perspective.
    /// - Live children set `dones = 0`, `winners = 255`, `next_actors = child.current_actor()`, and
    ///   write the exact child observation/privileged/token/equip/mask features.
    pub fn expand_topk_into_slices(
        &self,
        num_roots: usize,
        k: usize,
        actions_i64: &[i64],
        out: &mut EnvStepSlices<'_>,
    ) {
        self.expand_topk_impl(num_roots, k, actions_i64, None, 0, out);
    }

    /// Alias for [`Self::expand_topk_into_slices`] matching the `PyBatchEnv` entrypoint name.
    #[inline]
    pub fn expand_topk_into_ptrs(
        &self,
        num_roots: usize,
        k: usize,
        actions_i64: &[i64],
        out: &mut EnvStepSlices<'_>,
    ) {
        self.expand_topk_impl(num_roots, k, actions_i64, None, 0, out);
    }

    /// Pure non-mutating Rayon batched 2-ply lookahead probe: steps `actions1_i64[idx]` then
    /// `actions2_i64[idx]` from `self.envs[idx / k]` without mutating root states.
    pub fn expand_topk_2ply_into_slices(
        &self,
        num_roots: usize,
        k: usize,
        actions1_i64: &[i64],
        actions2_i64: &[i64],
        out: &mut EnvStepSlices<'_>,
    ) {
        self.expand_topk_impl(num_roots, k, actions1_i64, Some(actions2_i64), 0, out);
    }

    /// Observer-safe determinized 1-ply Rayon batched lookahead probe.
    ///
    /// When `determinize_seed != 0`, each scratch clone calls
    /// [`GameV2::determinize_for_observer`] seeded from `(determinize_seed, root_idx)` before
    /// stepping so all `k` siblings of a root share Common Random Numbers (CRN) within the world
    /// while removing opponent hand/pile and own pile/RNG clairvoyance.
    pub fn expand_topk_determinized_into_slices(
        &self,
        num_roots: usize,
        k: usize,
        actions_i64: &[i64],
        determinize_seed: u64,
        out: &mut EnvStepSlices<'_>,
    ) {
        self.expand_topk_impl(num_roots, k, actions_i64, None, determinize_seed, out);
    }

    /// Observer-safe determinized 2-ply Rayon batched lookahead probe (see
    /// [`Self::expand_topk_determinized_into_slices`]).
    pub fn expand_topk_2ply_determinized_into_slices(
        &self,
        num_roots: usize,
        k: usize,
        actions1_i64: &[i64],
        actions2_i64: &[i64],
        determinize_seed: u64,
        out: &mut EnvStepSlices<'_>,
    ) {
        self.expand_topk_impl(
            num_roots,
            k,
            actions1_i64,
            Some(actions2_i64),
            determinize_seed,
            out,
        );
    }

    #[inline]
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn expand_topk_impl(
        &self,
        num_roots: usize,
        k: usize,
        actions1_i64: &[i64],
        actions2_i64: Option<&[i64]>,
        determinize_seed: u64,
        out: &mut EnvStepSlices<'_>,
    ) {
        assert!((1..=16).contains(&k), "k must be in 1..=16, got {k}");
        assert!(
            num_roots <= self.envs.len(),
            "num_roots ({num_roots}) > num_envs ({})",
            self.envs.len()
        );
        let total = num_roots.checked_mul(k).expect("num_roots * k overflow");
        assert_eq!(actions1_i64.len(), total);
        if let Some(a2) = actions2_i64 {
            assert_eq!(a2.len(), total);
        }
        assert_eq!(out.next_actors.len(), total);
        if total == 0 {
            return;
        }

        let envs = &self.envs[..num_roots];
        let nums = &*self.fast_op_nums;
        let sv = self.schema_version;
        let priv_dim = self.priv_dim();
        let obs_dim = self.actor_obs_dim();
        let tok_dim = self.num_entity_tokens();

        #[allow(clippy::too_many_arguments)]
        let write_pad = |root_actor: u8,
                         root_round: u16,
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
            *n_act = root_actor;
            *rew = 0.0;
            *done = 2;
            *win_out = 255;
            *fin_round = 0;
            *fin_focus = 255;
            *cr = root_round;
            *chp = 0;
            *cal = 0;
            *fhp = 0;
            *fal = 0;
        };

        #[allow(clippy::too_many_arguments)]
        let write_meta = |res: &ProbeStepResult,
                          scratch: &GameV2,
                          root_actor: u8,
                          root_round: u16,
                          focus_seat: u8,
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
            match *res {
                ProbeStepResult::Pad => {
                    write_pad(
                        root_actor, root_round, n_act, rew, done, win_out, fin_round, fin_focus,
                        cr, chp, cal, fhp, fal,
                    );
                }
                ProbeStepResult::Terminal { winner } => {
                    *done = 1;
                    *win_out = winner;
                    *n_act = scratch.state.current_actor().unwrap_or(0);
                    *rew = if winner == root_actor {
                        1.0
                    } else if winner == (root_actor ^ 1) {
                        -1.0
                    } else {
                        0.0
                    };
                    let hp_diff = calc_hp_diff(&scratch.state)[0];
                    let alive = calc_char_alive_bits(&scratch.state);
                    *fin_round = scratch.state.round;
                    *fin_focus = focus_seat;
                    *cr = scratch.state.round;
                    *chp = hp_diff;
                    *cal = alive;
                    *fhp = hp_diff;
                    *fal = alive;
                }
                ProbeStepResult::Live { .. } => {
                    *done = 0;
                    *win_out = 255;
                    *n_act = scratch.state.current_actor().unwrap_or(0);
                    *rew = 0.0;
                    *fin_round = 0;
                    *fin_focus = 255;
                    *cr = scratch.state.round;
                    *chp = calc_hp_diff(&scratch.state)[0];
                    *cal = calc_char_alive_bits(&scratch.state);
                    *fhp = 0;
                    *fal = 0;
                }
            }
        };

        if let Some(oh) = out.opp_hand_ids.as_deref_mut() {
            oh.fill(0);
        }
        let mut scratch_md = vec![0i32; actions1_i64.len() * MY_DECK_SLOTS];
        let write_my_bag = out.my_pile_bag_ids.is_some();
        let write_opp_bag = out.opp_played_bag_ids.is_some();
        let mut scratch_my_bag = if write_my_bag {
            vec![0i32; actions1_i64.len() * V12_MY_PILE_BAG_SLOTS]
        } else {
            Vec::new()
        };
        let mut scratch_opp_bag = if write_opp_bag {
            vec![0i32; actions1_i64.len() * V12_OPP_PLAYED_BAG_SLOTS]
        } else {
            Vec::new()
        };
        let mb_par = if write_my_bag {
            rayon::iter::Either::Left(
                scratch_my_bag
                    .par_chunks_exact_mut(V12_MY_PILE_BAG_SLOTS)
                    .map(Some),
            )
        } else {
            rayon::iter::Either::Right(rayon::iter::repeat_n((), total).map(|_| None))
        };
        let ob_par = if write_opp_bag {
            rayon::iter::Either::Left(
                scratch_opp_bag
                    .par_chunks_exact_mut(V12_OPP_PLAYED_BAG_SLOTS)
                    .map(Some),
            )
        } else {
            rayon::iter::Either::Right(rayon::iter::repeat_n((), total).map(|_| None))
        };
        if let Some(nrs) = out.cur_nrs_packed.as_deref_mut() {
            nrs.fill(0);
        }
        if let Some(fk) = out.finished_first_ko_who.as_deref_mut() {
            fk.fill(255);
        }
        if let Some(fr) = out.finished_first_ko_round.as_deref_mut() {
            fr.fill(0);
        }
        if let Some(fs) = out.finished_slice_id.as_deref_mut() {
            fs.fill(255);
        }
        match &mut out.obs {
            ObsOutSlices::Bf16 {
                actor_obs,
                critic_priv,
            } => {
                actions1_i64
                    .par_iter()
                    .enumerate()
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                    .zip(scratch_md.par_chunks_exact_mut(MY_DECK_SLOTS))
                    .zip(mb_par)
                    .zip(ob_par)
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
                                                                                            (
                                                                                                (
                                                                                                    (
                                                                                                        idx,
                                                                                                        &a1_raw,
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
                                    ),
                                    md_out,
                                ),
                                mb_out,
                            ),
                            ob_out,
                        )| {
                            let slot = &envs[idx / k];
                            let root_actor = slot.game.state.current_actor().unwrap_or(0);
                            let root_round = slot.game.state.round;
                            if a1_raw < 0
                                || slot.game.state.is_terminal()
                                || (a1_raw as usize) >= ACTION_SPACE_SIZE
                                || ((slot.legal_bits >> (a1_raw as usize)) & 1) == 0
                            {
                                write_pad(
                                    root_actor, root_round, n_act, rew, done, win_out, fin_round,
                                    fin_focus, cr, chp, cal, fhp, fal,
                                );
                                fill_dummy_bf16(sv, a_out, t_out, eq_out, c_out, m_out);
                                return;
                            }
                            EXPAND_SCRATCH.with(|cell| {
                                let mut guard = cell.borrow_mut();
                                let scratch: &mut GameV2 = match guard.as_mut() {
                                    Some(b) => {
                                        slot.game.clone_into(b);
                                        b
                                    }
                                    None => guard.insert(Box::new(slot.game)),
                                };
                                if determinize_seed != 0 {
                                    let root_idx = (idx / k) as u64;
                                    let mixed = Self::splitmix64(determinize_seed.wrapping_add(
                                        root_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                    ));
                                    let det_u32 = ((mixed as u32) ^ ((mixed >> 32) as u32)).max(1);
                                    let mut det_rng = MinStdRng::new(det_u32);
                                    scratch.determinize_for_observer(root_actor, &mut det_rng);
                                }
                                let mut res =
                                    step_probe_action(scratch, nums, slot.legal_bits, a1_raw);
                                if let (ProbeStepResult::Live { legal_bits }, Some(a2_slice)) =
                                    (&res, actions2_i64)
                                {
                                    res = step_probe_action(
                                        scratch,
                                        nums,
                                        *legal_bits,
                                        a2_slice[idx],
                                    );
                                }
                                write_meta(
                                    &res,
                                    scratch,
                                    root_actor,
                                    root_round,
                                    slot.focus_seat,
                                    n_act,
                                    rew,
                                    done,
                                    win_out,
                                    fin_round,
                                    fin_focus,
                                    cr,
                                    chp,
                                    cal,
                                    fhp,
                                    fal,
                                );
                                match res {
                                    ProbeStepResult::Live { legal_bits } => {
                                        encode_game_bf16(
                                            sv, scratch, legal_bits, a_out, t_out, eq_out, c_out,
                                            m_out,
                                        );
                                        encode_my_deck_ids(scratch, md_out.try_into().unwrap());
                                        if let Some(mb_sl) = mb_out {
                                            encode_my_pile_bag_ids(
                                                scratch,
                                                mb_sl.try_into().unwrap(),
                                            );
                                        }
                                        if let Some(ob_sl) = ob_out {
                                            encode_opp_played_bag_ids(
                                                scratch,
                                                ob_sl.try_into().unwrap(),
                                            );
                                        }
                                    }
                                    ProbeStepResult::Pad | ProbeStepResult::Terminal { .. } => {
                                        fill_dummy_bf16(sv, a_out, t_out, eq_out, c_out, m_out);
                                    }
                                }
                            });
                        },
                    );
            }
            ObsOutSlices::F32 {
                actor_obs,
                critic_priv,
            } => {
                actions1_i64
                    .par_iter()
                    .enumerate()
                    .zip(actor_obs.par_chunks_exact_mut(obs_dim))
                    .zip(out.token_ids.par_chunks_exact_mut(tok_dim))
                    .zip(out.char_equip_ids.par_chunks_exact_mut(CHAR_EQUIP_SLOTS))
                    .zip(critic_priv.par_chunks_exact_mut(priv_dim))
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
                    .zip(scratch_md.par_chunks_exact_mut(MY_DECK_SLOTS))
                    .zip(mb_par)
                    .zip(ob_par)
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
                                                                                            (
                                                                                                (
                                                                                                    (
                                                                                                        idx,
                                                                                                        &a1_raw,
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
                                    ),
                                    md_out,
                                ),
                                mb_out,
                            ),
                            ob_out,
                        )| {
                            let slot = &envs[idx / k];
                            let root_actor = slot.game.state.current_actor().unwrap_or(0);
                            let root_round = slot.game.state.round;
                            if a1_raw < 0
                                || slot.game.state.is_terminal()
                                || (a1_raw as usize) >= ACTION_SPACE_SIZE
                                || ((slot.legal_bits >> (a1_raw as usize)) & 1) == 0
                            {
                                write_pad(
                                    root_actor, root_round, n_act, rew, done, win_out, fin_round,
                                    fin_focus, cr, chp, cal, fhp, fal,
                                );
                                fill_dummy_f32(sv, a_out, t_out, eq_out, c_out, m_out);
                                return;
                            }
                            EXPAND_SCRATCH.with(|cell| {
                                let mut guard = cell.borrow_mut();
                                let scratch: &mut GameV2 = match guard.as_mut() {
                                    Some(b) => {
                                        slot.game.clone_into(b);
                                        b
                                    }
                                    None => guard.insert(Box::new(slot.game)),
                                };
                                if determinize_seed != 0 {
                                    let root_idx = (idx / k) as u64;
                                    let mixed = Self::splitmix64(determinize_seed.wrapping_add(
                                        root_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                    ));
                                    let det_u32 = ((mixed as u32) ^ ((mixed >> 32) as u32)).max(1);
                                    let mut det_rng = MinStdRng::new(det_u32);
                                    scratch.determinize_for_observer(root_actor, &mut det_rng);
                                }
                                let mut res =
                                    step_probe_action(scratch, nums, slot.legal_bits, a1_raw);
                                if let (ProbeStepResult::Live { legal_bits }, Some(a2_slice)) =
                                    (&res, actions2_i64)
                                {
                                    res = step_probe_action(
                                        scratch,
                                        nums,
                                        *legal_bits,
                                        a2_slice[idx],
                                    );
                                }
                                write_meta(
                                    &res,
                                    scratch,
                                    root_actor,
                                    root_round,
                                    slot.focus_seat,
                                    n_act,
                                    rew,
                                    done,
                                    win_out,
                                    fin_round,
                                    fin_focus,
                                    cr,
                                    chp,
                                    cal,
                                    fhp,
                                    fal,
                                );
                                match res {
                                    ProbeStepResult::Live { legal_bits } => {
                                        encode_game_f32(
                                            sv, scratch, legal_bits, a_out, t_out, eq_out, c_out,
                                            m_out,
                                        );
                                        encode_my_deck_ids(scratch, md_out.try_into().unwrap());
                                        if let Some(mb_sl) = mb_out {
                                            encode_my_pile_bag_ids(
                                                scratch,
                                                mb_sl.try_into().unwrap(),
                                            );
                                        }
                                        if let Some(ob_sl) = ob_out {
                                            encode_opp_played_bag_ids(
                                                scratch,
                                                ob_sl.try_into().unwrap(),
                                            );
                                        }
                                    }
                                    ProbeStepResult::Pad | ProbeStepResult::Terminal { .. } => {
                                        fill_dummy_f32(sv, a_out, t_out, eq_out, c_out, m_out);
                                    }
                                }
                            });
                        },
                    );
            }
        }
        if let Some(md) = out.my_deck_ids.as_deref_mut() {
            md.copy_from_slice(&scratch_md);
        }
        if let Some(mb) = out.my_pile_bag_ids.as_deref_mut() {
            mb.copy_from_slice(&scratch_my_bag);
        }
        if let Some(ob) = out.opp_played_bag_ids.as_deref_mut() {
            ob.copy_from_slice(&scratch_opp_bag);
        }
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
    fn pack_nrs_u32_counts_special_energy_for_skirk_and_mavuika() {
        let reg = &REGISTRY_V2;
        let skirk_ci = reg.find_char(1116).expect("Skirk 1116");
        let mavuika_ci = reg.find_char(1315).expect("Mavuika 1315");
        let mut st = GameStateV2::default();
        st.players[0].characters[0].def_idx = skirk_ci;
        st.players[0].characters[0].alive = true;
        st.players[0].characters[0].extra_vars = [0; 4];
        let cdef = &reg.characters[skirk_ci as usize];
        let mut extra_idx = 0usize;
        for vc in cdef.var_configs {
            if retaim_core::v2::primitives::is_core_char_var_id(vc.var_id) {
                continue;
            }
            if vc.var_id == cdef.special_energy_var {
                st.players[0].characters[0].extra_vars[extra_idx] = 2;
                break;
            }
            extra_idx += 1;
        }
        st.players[1].characters[0].def_idx = mavuika_ci;
        st.players[1].characters[0].alive = true;
        let cdef_m = &reg.characters[mavuika_ci as usize];
        let mut m_idx = 0usize;
        for vc in cdef_m.var_configs {
            if retaim_core::v2::primitives::is_core_char_var_id(vc.var_id) {
                continue;
            }
            if vc.var_id == cdef_m.special_energy_var {
                st.players[1].characters[0].extra_vars[m_idx] = 3;
                break;
            }
            m_idx += 1;
        }
        let packed = pack_nrs_u32(&st, 0);
        assert_eq!(packed & 0xF, 2, "p0_en must include Skirk special energy");
        assert_eq!(
            (packed >> 4) & 0xF,
            3,
            "p1_en must include Mavuika special energy"
        );
    }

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

    #[test]
    fn expand_topk_into_ptrs_preserves_roots_matches_direct_clone_and_handles_terminals() {
        let num_roots = 8usize;
        let k = 4usize;
        let mut env = RustBatchEnv::new(num_roots, 4242, 0.0);

        // Advance a couple steps so roots span multiple phases (InitHands -> Action/Roll/etc.)
        let mut step_out = StepBatchOut::new(num_roots);
        env.encode_all_into(&mut step_out);
        for _ in 0..3 {
            let acts: Vec<usize> = env
                .envs
                .iter()
                .map(|s| s.legal_bits.trailing_zeros() as usize)
                .collect();
            env.step_batch_into(&acts, &mut step_out);
        }

        // Snapshot all root games before expansion to verify bit-identical immutability.
        let root_snapshots: Vec<(GameV2, u128)> =
            env.envs.iter().map(|s| (s.game, s.legal_bits)).collect();

        // Build actions_i64 [num_roots * k]: up to 3 legal actions + 1 pad (-1) or illegal action
        let mut actions_i64 = vec![-1i64; num_roots * k];
        for (r, slot) in env.envs.iter().enumerate() {
            let mut bits = slot.legal_bits;
            let mut j = 0usize;
            while bits != 0 && j + 1 < k {
                let a = bits.trailing_zeros() as usize;
                actions_i64[r * k + j] = a as i64;
                bits &= bits - 1;
                j += 1;
            }
            // Last slot tests explicit pad (-1) on even roots and illegal action on odd roots
            if r % 2 == 1 {
                let illegal = (0..ACTION_SPACE_SIZE)
                    .find(|&a| ((slot.legal_bits >> a) & 1) == 0)
                    .map(|a| a as i64)
                    .unwrap_or(-1);
                actions_i64[r * k + (k - 1)] = illegal;
            }
        }

        let total = num_roots * k;
        let mut actor_obs = vec![f32::NAN; total * ACTOR_OBS_DIM];
        let mut critic_priv = vec![f32::NAN; total * PRIVILEGED_DIM];
        let mut token_ids = vec![-999i32; total * NUM_ENTITY_TOKENS];
        let mut char_equip_ids = vec![-999i32; total * CHAR_EQUIP_SLOTS];
        let mut action_mask_f32 = vec![f32::NAN; total * ACTION_SPACE_SIZE];
        let mut next_actors = vec![99u8; total];
        let mut rewards = vec![f32::NAN; total];
        let mut dones = vec![99u8; total];
        let mut winners = vec![99u8; total];
        let mut finished_rounds = vec![0u16; total];
        let mut finished_focus_seat = vec![0u8; total];
        let mut cur_rounds = vec![0u16; total];
        let mut cur_hp_diff_p0 = vec![0i16; total];
        let mut cur_char_alive_bits = vec![0u8; total];
        let mut finished_hp_diff_p0 = vec![0i16; total];
        let mut finished_char_alive_bits = vec![0u8; total];

        {
            let mut slices = EnvStepSlices {
                obs: ObsOutSlices::F32 {
                    actor_obs: &mut actor_obs,
                    critic_priv: &mut critic_priv,
                },
                token_ids: &mut token_ids,
                char_equip_ids: &mut char_equip_ids,
                action_mask_f32: &mut action_mask_f32,
                next_actors: &mut next_actors,
                rewards: &mut rewards,
                dones: &mut dones,
                winners: &mut winners,
                finished_rounds: &mut finished_rounds,
                finished_focus_seat: &mut finished_focus_seat,
                cur_rounds: &mut cur_rounds,
                cur_hp_diff_p0: &mut cur_hp_diff_p0,
                cur_char_alive_bits: &mut cur_char_alive_bits,
                finished_hp_diff_p0: &mut finished_hp_diff_p0,
                finished_char_alive_bits: &mut finished_char_alive_bits,
                opp_hand_ids: None,
                my_deck_ids: None,
                cur_nrs_packed: None,
                finished_first_ko_who: None,
                finished_first_ko_round: None,
                finished_slice_id: None,
                my_pile_bag_ids: None,
                opp_played_bag_ids: None,
            };
            env.expand_topk_into_ptrs(num_roots, k, &actions_i64, &mut slices);
        }

        // 1. Roots must be bit-identical after expand_topk_into_ptrs.
        for (r, (snap_game, snap_bits)) in root_snapshots.iter().enumerate() {
            assert_eq!(env.envs[r].game, *snap_game, "root {r} GameV2 mutated");
            assert_eq!(
                env.envs[r].legal_bits, *snap_bits,
                "root {r} legal_bits mutated"
            );
        }

        // 2. Verify every child slot matches stepping a directly cloned GameV2.
        for (r, (snap_game, _)) in root_snapshots.iter().enumerate() {
            for j in 0..k {
                let idx = r * k + j;
                let a_raw = actions_i64[idx];
                let a_slice = &actor_obs[idx * ACTOR_OBS_DIM..(idx + 1) * ACTOR_OBS_DIM];
                let c_slice = &critic_priv[idx * PRIVILEGED_DIM..(idx + 1) * PRIVILEGED_DIM];
                let t_slice = &token_ids[idx * NUM_ENTITY_TOKENS..(idx + 1) * NUM_ENTITY_TOKENS];
                let eq_slice =
                    &char_equip_ids[idx * CHAR_EQUIP_SLOTS..(idx + 1) * CHAR_EQUIP_SLOTS];
                let m_slice =
                    &action_mask_f32[idx * ACTION_SPACE_SIZE..(idx + 1) * ACTION_SPACE_SIZE];

                assert!(
                    a_slice.iter().all(|v| v.is_finite()),
                    "NaN in actor_obs[{idx}]"
                );
                assert!(
                    c_slice.iter().all(|v| v.is_finite()),
                    "NaN in critic_priv[{idx}]"
                );
                assert!(m_slice.iter().all(|v| v.is_finite()), "NaN in mask[{idx}]");

                if j == k - 1 || a_raw < 0 {
                    assert_eq!(dones[idx], 2, "expected pad sentinel dones=2 at ({r},{j})");
                    assert_eq!(a_slice[OPP_DECK_PRESENT_OFFSET], 1.0);
                    assert_eq!(m_slice[0], 1.0);
                    continue;
                }

                let mut expected_game = *snap_game;
                let is_choose = expected_game.state.waiting.is_choose_active();
                let act = Action::from_index(a_raw as usize, is_choose).unwrap();
                let mut outcome = expected_game.step_rl(&REGISTRY_V2, act);
                let mut expected_bits = 0u128;
                if !outcome.terminal {
                    expected_bits = advance_forced_states(&mut expected_game);
                    if expected_game.state.is_terminal() {
                        outcome.terminal = true;
                        outcome.winner = expected_game.state.winner;
                    }
                }
                if outcome.terminal {
                    assert_eq!(dones[idx], 1);
                    assert_eq!(winners[idx], outcome.winner);
                } else {
                    assert_eq!(dones[idx], 0);
                    assert_eq!(winners[idx], 255);
                    assert_eq!(
                        next_actors[idx],
                        expected_game.state.current_actor().unwrap_or(0)
                    );
                    let mut exp_a = [0.0f32; ACTOR_OBS_DIM];
                    let mut exp_c = [0.0f32; PRIVILEGED_DIM];
                    let mut exp_t = [0i32; NUM_ENTITY_TOKENS];
                    let mut exp_eq = [0i32; CHAR_EQUIP_SLOTS];
                    let mut exp_m = [0.0f32; ACTION_SPACE_SIZE];
                    let _ = retaim_core::encoder::encode_observation_f32_mask_with_bits(
                        &REGISTRY_V2,
                        &expected_game,
                        expected_bits,
                        &mut exp_a,
                        &mut exp_t,
                        &mut exp_eq,
                        &mut exp_c,
                        &mut exp_m,
                    );
                    assert_eq!(a_slice, &exp_a[..], "actor_obs mismatch at ({r},{j})");
                    assert_eq!(c_slice, &exp_c[..], "critic_priv mismatch at ({r},{j})");
                    assert_eq!(t_slice, &exp_t[..], "token_ids mismatch at ({r},{j})");
                    assert_eq!(
                        eq_slice,
                        &exp_eq[..],
                        "char_equip_ids mismatch at ({r},{j})"
                    );
                    assert_eq!(m_slice, &exp_m[..], "mask mismatch at ({r},{j})");
                }
            }
        }

        // 3. Test terminal kill handling: advance a single env until a legal move causes terminal win/loss,
        //    or set up a 1-HP last-character kill scenario and verify dones=1 + exact winner + rewards=±1.
        let mut term_env = RustBatchEnv::new(1, 7777, 0.0);
        let mut single_out = StepBatchOut::new(1);
        term_env.encode_all_into(&mut single_out);
        let mut saw_terminal_probe = false;
        for _ in 0..400 {
            let slot = &term_env.envs[0];
            let root_actor = slot.game.state.current_actor().unwrap_or(0);
            let mut probe_acts = [-1i64; 16];
            let mut bits = slot.legal_bits;
            let mut cnt = 0usize;
            while bits != 0 && cnt < 16 {
                probe_acts[cnt] = bits.trailing_zeros() as i64;
                bits &= bits - 1;
                cnt += 1;
            }
            let mut a_b = vec![0u16; 16 * ACTOR_OBS_DIM];
            let mut c_b = vec![0u16; 16 * PRIVILEGED_DIM];
            let mut t_b = vec![0i32; 16 * NUM_ENTITY_TOKENS];
            let mut eq_b = vec![0i32; 16 * CHAR_EQUIP_SLOTS];
            let mut m_b = vec![0.0f32; 16 * ACTION_SPACE_SIZE];
            let mut na_b = vec![0u8; 16];
            let mut r_b = vec![0.0f32; 16];
            let mut d_b = vec![0u8; 16];
            let mut w_b = vec![255u8; 16];
            let mut fr_b = vec![0u16; 16];
            let mut ff_b = vec![255u8; 16];
            let mut cr_b = vec![0u16; 16];
            let mut chp_b = vec![0i16; 16];
            let mut cal_b = vec![0u8; 16];
            let mut fhp_b = vec![0i16; 16];
            let mut fal_b = vec![0u8; 16];
            {
                let mut slices = EnvStepSlices {
                    obs: ObsOutSlices::Bf16 {
                        actor_obs: &mut a_b,
                        critic_priv: &mut c_b,
                    },
                    token_ids: &mut t_b,
                    char_equip_ids: &mut eq_b,
                    action_mask_f32: &mut m_b,
                    next_actors: &mut na_b,
                    rewards: &mut r_b,
                    dones: &mut d_b,
                    winners: &mut w_b,
                    finished_rounds: &mut fr_b,
                    finished_focus_seat: &mut ff_b,
                    cur_rounds: &mut cr_b,
                    cur_hp_diff_p0: &mut chp_b,
                    cur_char_alive_bits: &mut cal_b,
                    finished_hp_diff_p0: &mut fhp_b,
                    finished_char_alive_bits: &mut fal_b,
                    opp_hand_ids: None,
                    my_deck_ids: None,
                    cur_nrs_packed: None,
                    finished_first_ko_who: None,
                    finished_first_ko_round: None,
                    finished_slice_id: None,
                    my_pile_bag_ids: None,
                    opp_played_bag_ids: None,
                };
                term_env.expand_topk_into_ptrs(1, 16, &probe_acts, &mut slices);
            }
            for j in 0..cnt {
                if d_b[j] == 1 {
                    let expected_rew = if w_b[j] == root_actor {
                        1.0
                    } else if w_b[j] == (root_actor ^ 1) {
                        -1.0
                    } else {
                        0.0
                    };
                    assert_eq!(r_b[j], expected_rew);
                    assert_eq!(
                        a_b[j * ACTOR_OBS_DIM + OPP_DECK_PRESENT_OFFSET],
                        f32_to_bf16_bits(1.0)
                    );
                    saw_terminal_probe = true;
                    break;
                }
            }
            if saw_terminal_probe {
                break;
            }
            // Step forward with a skill-preferring action so the game finishes quickly
            let bits_now = term_env.envs[0].legal_bits;
            let next_act = (3..7)
                .find(|&a| ((bits_now >> a) & 1) != 0)
                .unwrap_or_else(|| bits_now.trailing_zeros() as usize);
            term_env.step_batch_into(&[next_act], &mut single_out);
            if single_out.dones[0] {
                break;
            }
        }
        assert!(
            saw_terminal_probe,
            "expected to encounter at least one terminal probe during greedy game"
        );
    }

    #[test]
    fn expand_topk_determinized_is_crn_repeatable_and_non_mutating() {
        let num_roots = 8usize;
        let k = 4usize;
        let mut env = RustBatchEnv::new(num_roots, 7777, 0.0);
        let mut step_out = StepBatchOut::new(num_roots);
        env.encode_all_into(&mut step_out);
        for _ in 0..4 {
            let acts: Vec<usize> = env
                .envs
                .iter()
                .map(|s| s.legal_bits.trailing_zeros() as usize)
                .collect();
            env.step_batch_into(&acts, &mut step_out);
        }

        let snapshots: Vec<(GameV2, u128)> =
            env.envs.iter().map(|s| (s.game, s.legal_bits)).collect();
        let mut actions_i64 = vec![-1i64; num_roots * k];
        for (r, slot) in env.envs.iter().enumerate() {
            let mut bits = slot.legal_bits;
            let mut j = 0usize;
            while bits != 0 && j < k {
                actions_i64[r * k + j] = bits.trailing_zeros() as i64;
                bits &= bits - 1;
                j += 1;
            }
        }

        let run_once = |seed: u64| {
            let total = num_roots * k;
            let mut actor_obs = vec![0.0f32; total * ACTOR_OBS_DIM];
            let mut critic_priv = vec![0.0f32; total * PRIVILEGED_DIM];
            let mut token_ids = vec![0i32; total * NUM_ENTITY_TOKENS];
            let mut char_equip_ids = vec![0i32; total * CHAR_EQUIP_SLOTS];
            let mut action_mask_f32 = vec![0.0f32; total * ACTION_SPACE_SIZE];
            let mut next_actors = vec![0u8; total];
            let mut rewards = vec![0.0f32; total];
            let mut dones = vec![0u8; total];
            let mut winners = vec![0u8; total];
            let mut finished_rounds = vec![0u16; total];
            let mut finished_focus_seat = vec![0u8; total];
            let mut cur_rounds = vec![0u16; total];
            let mut cur_hp_diff_p0 = vec![0i16; total];
            let mut cur_char_alive_bits = vec![0u8; total];
            let mut finished_hp_diff_p0 = vec![0i16; total];
            let mut finished_char_alive_bits = vec![0u8; total];
            let mut slices = EnvStepSlices {
                obs: ObsOutSlices::F32 {
                    actor_obs: &mut actor_obs,
                    critic_priv: &mut critic_priv,
                },
                token_ids: &mut token_ids,
                char_equip_ids: &mut char_equip_ids,
                action_mask_f32: &mut action_mask_f32,
                next_actors: &mut next_actors,
                rewards: &mut rewards,
                dones: &mut dones,
                winners: &mut winners,
                finished_rounds: &mut finished_rounds,
                finished_focus_seat: &mut finished_focus_seat,
                cur_rounds: &mut cur_rounds,
                cur_hp_diff_p0: &mut cur_hp_diff_p0,
                cur_char_alive_bits: &mut cur_char_alive_bits,
                finished_hp_diff_p0: &mut finished_hp_diff_p0,
                finished_char_alive_bits: &mut finished_char_alive_bits,
                opp_hand_ids: None,
                my_deck_ids: None,
                cur_nrs_packed: None,
                finished_first_ko_who: None,
                finished_first_ko_round: None,
                finished_slice_id: None,
                my_pile_bag_ids: None,
                opp_played_bag_ids: None,
            };
            env.expand_topk_determinized_into_slices(num_roots, k, &actions_i64, seed, &mut slices);
            (actor_obs, critic_priv, token_ids, dones, next_actors)
        };

        let out_a = run_once(123_456_789);
        let out_b = run_once(123_456_789);
        let out_c = run_once(987_654_321);

        // Roots must remain bit-identical.
        for (r, (snap_game, snap_bits)) in snapshots.iter().enumerate() {
            assert_eq!(env.envs[r].game, *snap_game, "root {r} GameV2 mutated");
            assert_eq!(env.envs[r].legal_bits, *snap_bits, "root {r} mask mutated");
        }
        // Same determinize_seed must produce identical outputs.
        assert_eq!(out_a.0, out_b.0);
        assert_eq!(out_a.1, out_b.1);
        assert_eq!(out_a.2, out_b.2);
        assert_eq!(out_a.3, out_b.3);
        assert_eq!(out_a.4, out_b.4);
        // Distinct seeds must produce finite observations with no NaNs.
        assert!(out_a.0.iter().all(|v| v.is_finite()));
        assert!(out_c.0.iter().all(|v| v.is_finite()));
        assert!(out_a.1.iter().all(|v| v.is_finite()));
        assert!(out_c.1.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn opp_hand_ids_populated_on_reset_and_step() {
        let n = 4usize;
        let mut env = RustBatchEnv::new(n, 4242, 0.0);
        let mut a = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut c = vec![0.0f32; n * PRIVILEGED_DIM];
        let mut t = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut eq = vec![0i32; n * CHAR_EQUIP_SLOTS];
        let mut m = vec![0.0f32; n * ACTION_SPACE_SIZE];
        let mut na = vec![0u8; n];
        let mut rew = vec![0.0f32; n];
        let mut d = vec![0u8; n];
        let mut w = vec![255u8; n];
        let mut fr = vec![0u16; n];
        let mut ff = vec![255u8; n];
        let mut cr = vec![0u16; n];
        let mut chp = vec![0i16; n];
        let mut cal = vec![0u8; n];
        let mut fhp = vec![0i16; n];
        let mut fal = vec![0u8; n];
        let mut oh = vec![-1i32; n * OPP_HAND_SLOTS];
        let mut slices = EnvStepSlices {
            obs: ObsOutSlices::F32 {
                actor_obs: &mut a,
                critic_priv: &mut c,
            },
            token_ids: &mut t,
            char_equip_ids: &mut eq,
            action_mask_f32: &mut m,
            next_actors: &mut na,
            rewards: &mut rew,
            dones: &mut d,
            winners: &mut w,
            finished_rounds: &mut fr,
            finished_focus_seat: &mut ff,
            cur_rounds: &mut cr,
            cur_hp_diff_p0: &mut chp,
            cur_char_alive_bits: &mut cal,
            finished_hp_diff_p0: &mut fhp,
            finished_char_alive_bits: &mut fal,
            opp_hand_ids: Some(&mut oh),
            my_deck_ids: None,
            cur_nrs_packed: None,
            finished_first_ko_who: None,
            finished_first_ko_round: None,
            finished_slice_id: None,
            my_pile_bag_ids: None,
            opp_played_bag_ids: None,
        };
        env.reset_range_into_slices(0..n, &mut slices);
        assert!(
            slices
                .opp_hand_ids
                .as_deref()
                .unwrap()
                .iter()
                .any(|&id| id > 0),
            "expected non-zero opp_hand_ids after reset"
        );
        let acts: Vec<usize> = env
            .envs
            .iter()
            .map(|s| s.legal_bits.trailing_zeros() as usize)
            .collect();
        env.step_range_into_slices(0..n, &acts, &mut slices);
        assert!(
            oh.iter().any(|&id| id > 0),
            "expected non-zero opp_hand_ids after step"
        );
        assert!(
            oh.iter()
                .all(|&id| id >= 0 && (id as usize) < retaim_core::encoder::DENSE_VOCAB_SIZE)
        );
    }

    #[test]
    fn rng_seed_clamp_avoids_zero_mod_m() {
        let pool = DeckPool::builtin_v73();
        // `seed=0x7FFF_FFFE` -> slot 0 raw seed `0x7FFF_FFFF` (== M).
        let env_m = RustBatchEnv::with_decks(1, 0x7FFF_FFFE, 0.0, pool.clone(), 0.0);
        let mut r_m = env_m.envs[0].game.state.rng;
        assert_ne!(r_m.raw_state() % 2_147_483_647, 0);
        assert_ne!(r_m.step(), 0);
        // `seed=u32::MAX` -> slot 0 raw seed `0` (wrapping_add(1)).
        let env_z = RustBatchEnv::with_decks(1, u32::MAX, 0.0, pool.clone(), 0.0);
        let mut r_z = env_z.envs[0].game.state.rng;
        assert_ne!(r_z.raw_state() % 2_147_483_647, 0);
        assert_ne!(r_z.step(), 0);
        // `paired_focus_eval` with `seed=0x7FFF_FFFE` -> pair 0 raw `pair_seed == M`.
        let env_p = RustBatchEnv::paired_focus_eval(2, 0x7FFF_FFFE, &pool, &pool);
        for slot in &env_p.envs {
            let mut r = slot.game.state.rng;
            assert_ne!(r.raw_state() % 2_147_483_647, 0);
            assert_ne!(r.step(), 0);
        }
    }

    #[test]
    fn v9_curriculum_nrs_my_deck_ids_and_lethal_capture_work() {
        let n = 64usize;
        let mut env = RustBatchEnv::with_decks(n, 2026_1225, 0.0, DeckPool::builtin_v73(), 0.0);
        env.configure_v9_curriculum(None, Some([0.25, 0.20, 0.40, 0.15]));
        let mut seen_slices = [0usize; 4];
        for slot in &env.envs {
            assert!(slot.slice_id < 4, "unexpected slice_id {}", slot.slice_id);
            seen_slices[slot.slice_id as usize] += 1;
        }
        assert!(
            seen_slices.iter().all(|&c| c > 0),
            "expected all 4 slices in 64 envs, got {seen_slices:?}"
        );

        let mut a = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut c = vec![0.0f32; n * PRIVILEGED_DIM];
        let mut t = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut eq = vec![0i32; n * CHAR_EQUIP_SLOTS];
        let mut m = vec![0.0f32; n * ACTION_SPACE_SIZE];
        let mut na = vec![0u8; n];
        let mut rew = vec![0.0f32; n];
        let mut d = vec![0u8; n];
        let mut w = vec![255u8; n];
        let mut fr = vec![0u16; n];
        let mut ff = vec![255u8; n];
        let mut cr = vec![0u16; n];
        let mut chp = vec![0i16; n];
        let mut cal = vec![0u8; n];
        let mut fhp = vec![0i16; n];
        let mut fal = vec![0u8; n];
        let mut md = vec![-1i32; n * MY_DECK_SLOTS];
        let mut nrs = vec![0u32; n];
        let mut fko = vec![0u8; n];
        let mut fkor = vec![0u8; n];
        let mut fsid = vec![0u8; n];
        let mut slices = EnvStepSlices {
            obs: ObsOutSlices::F32 {
                actor_obs: &mut a,
                critic_priv: &mut c,
            },
            token_ids: &mut t,
            char_equip_ids: &mut eq,
            action_mask_f32: &mut m,
            next_actors: &mut na,
            rewards: &mut rew,
            dones: &mut d,
            winners: &mut w,
            finished_rounds: &mut fr,
            finished_focus_seat: &mut ff,
            cur_rounds: &mut cr,
            cur_hp_diff_p0: &mut chp,
            cur_char_alive_bits: &mut cal,
            finished_hp_diff_p0: &mut fhp,
            finished_char_alive_bits: &mut fal,
            opp_hand_ids: None,
            my_deck_ids: Some(&mut md),
            cur_nrs_packed: Some(&mut nrs),
            finished_first_ko_who: Some(&mut fko),
            finished_first_ko_round: Some(&mut fkor),
            finished_slice_id: Some(&mut fsid),
            my_pile_bag_ids: None,
            opp_played_bag_ids: None,
        };
        env.encode_all_into_slices(&mut slices);
        for row in slices
            .my_deck_ids
            .as_deref()
            .unwrap()
            .as_chunks::<MY_DECK_SLOTS>()
            .0
        {
            assert!(row.iter().all(|&x| x > 0), "expected 30 non-zero deck IDs");
            assert!(
                row.windows(2).all(|win| win[0] <= win[1]),
                "my_deck_ids must be sorted ascending"
            );
        }
        assert!(
            slices
                .cur_nrs_packed
                .as_deref()
                .unwrap()
                .iter()
                .all(|&v| (v >> 28) == 3),
            "initial ko_bits must be 3 (none)"
        );

        env.enable_lethal_capture(32);
        let mut saw_ko = false;
        let mut saw_cand = false;
        for _ in 0..80 {
            let acts: Vec<usize> = env
                .envs
                .iter()
                .map(|s| {
                    (3..7)
                        .find(|&idx| ((s.legal_bits >> idx) & 1) != 0)
                        .unwrap_or_else(|| s.legal_bits.trailing_zeros() as usize)
                })
                .collect();
            let am: Vec<i32> = acts.iter().map(|&x| x as i32).collect();
            env.step_range_into_slices_with_argmax(0..n, &acts, Some(&am), &mut slices);
            let fsid_s = slices.finished_slice_id.as_deref().unwrap();
            let fko_s = slices.finished_first_ko_who.as_deref().unwrap();
            let fkor_s = slices.finished_first_ko_round.as_deref().unwrap();
            for i in 0..n {
                if slices.dones[i] != 0 {
                    assert!(fsid_s[i] < 4, "finished_slice_id must be in 0..4");
                    if fko_s[i] <= 2 && fkor_s[i] >= 1 {
                        saw_ko = true;
                    }
                }
            }
            if !saw_cand {
                let cands = env.take_lethal_candidates();
                if !cands.is_empty() {
                    saw_cand = true;
                }
            }
            if saw_ko && saw_cand {
                break;
            }
        }
        assert!(
            saw_cand,
            "expected lethal capture ring to record candidates"
        );
        assert!(
            saw_ko,
            "expected at least one finished game with first_ko telemetry"
        );
    }

    #[test]
    fn v9_curriculum_sharp_mirror_prob_controls_exact_mirrors() {
        let n = 32usize;
        let pool = DeckPool::builtin_v73();
        let mut env_mirror = RustBatchEnv::with_decks(n, 12345, 0.0, pool.clone(), 0.0);
        env_mirror.configure_v9_curriculum_with_mirror(None, Some([1.0, 0.0, 0.0, 0.0]), 1.0);
        for slot in &env_mirror.envs {
            assert_eq!(slot.slice_id, 0);
            let p0 = &slot.game.state.players[0];
            let p1 = &slot.game.state.players[1];
            assert_eq!(p0.initial_char_ids, p1.initial_char_ids);
            assert_eq!(p0.initial_pile_defs.len(), p1.initial_pile_defs.len());
            let mut d0 = p0.initial_pile_defs.as_slice().to_vec();
            let mut d1 = p1.initial_pile_defs.as_slice().to_vec();
            d0.sort_unstable();
            d1.sort_unstable();
            assert_eq!(d0, d1);
        }

        // `sharp_mirror_prob = 0.0` must stay bit-identical to `configure_v9_curriculum`.
        let mut env_a = RustBatchEnv::with_decks(n, 54321, 0.0, pool.clone(), 0.0);
        env_a.configure_v9_curriculum(None, Some([0.25, 0.20, 0.40, 0.15]));
        let mut env_b = RustBatchEnv::with_decks(n, 54321, 0.0, pool, 0.0);
        env_b.configure_v9_curriculum_with_mirror(None, Some([0.25, 0.20, 0.40, 0.15]), 0.0);
        for (sa, sb) in env_a.envs.iter().zip(env_b.envs.iter()) {
            assert_eq!(sa.slice_id, sb.slice_id);
            assert_eq!(
                sa.game.state.players[0].initial_char_ids,
                sb.game.state.players[0].initial_char_ids
            );
            assert_eq!(
                sa.game.state.players[1].initial_char_ids,
                sb.game.state.players[1].initial_char_ids
            );
            assert_eq!(
                sa.game.state.players[0].initial_pile_defs.as_slice(),
                sb.game.state.players[0].initial_pile_defs.as_slice()
            );
        }
    }

    #[test]
    fn v10_schema_batch_env_encodes_priv96_f32_and_bf16() {
        let n = 4usize;
        let pool = DeckPool::builtin_meta();
        let mut env = RustBatchEnv::with_decks(n, 202612, 0.0, pool, 0.0);
        env.set_schema_version(V10_SCHEMA_VERSION).unwrap();
        assert_eq!(env.schema_version(), 10);
        assert_eq!(env.priv_dim(), 96);
        assert!(env.set_schema_version(8).is_err());

        let mut actor_f32 = vec![0.0f32; n * ACTOR_OBS_DIM];
        let mut priv_f32 = vec![0.0f32; n * V10_PRIVILEGED_DIM];
        let mut tok = vec![0i32; n * NUM_ENTITY_TOKENS];
        let mut eq = vec![0i32; n * CHAR_EQUIP_SLOTS];
        let mut mask = vec![0.0f32; n * ACTION_SPACE_SIZE];
        let mut next_actors = vec![0u8; n];
        let mut rewards = vec![0.0f32; n];
        let mut dones = vec![0u8; n];
        let mut winners = vec![0u8; n];
        let mut fin_rounds = vec![0u16; n];
        let mut fin_focus = vec![0u8; n];
        let mut cur_rounds = vec![0u16; n];
        let mut cur_hp = vec![0i16; n];
        let mut cur_alive = vec![0u8; n];
        let mut fin_hp = vec![0i16; n];
        let mut fin_alive = vec![0u8; n];
        {
            let mut slices = EnvStepSlices {
                obs: ObsOutSlices::F32 {
                    actor_obs: &mut actor_f32,
                    critic_priv: &mut priv_f32,
                },
                token_ids: &mut tok,
                char_equip_ids: &mut eq,
                action_mask_f32: &mut mask,
                next_actors: &mut next_actors,
                rewards: &mut rewards,
                dones: &mut dones,
                winners: &mut winners,
                finished_rounds: &mut fin_rounds,
                finished_focus_seat: &mut fin_focus,
                cur_rounds: &mut cur_rounds,
                cur_hp_diff_p0: &mut cur_hp,
                cur_char_alive_bits: &mut cur_alive,
                finished_hp_diff_p0: &mut fin_hp,
                finished_char_alive_bits: &mut fin_alive,
                opp_hand_ids: None,
                my_deck_ids: None,
                cur_nrs_packed: None,
                finished_first_ko_who: None,
                finished_first_ko_round: None,
                finished_slice_id: None,
                my_pile_bag_ids: None,
                opp_played_bag_ids: None,
            };
            env.encode_all_into_slices(&mut slices);
        }
        assert!(actor_f32.iter().all(|v| v.is_finite()));
        for row in priv_f32.as_chunks::<V10_PRIVILEGED_DIM>().0 {
            for &v in &row[32..96] {
                assert!(v == 0.0 || v == 1.0, "non-binary v10 priv tail: {v}");
            }
        }

        let mut actor_bf16 = vec![0u16; n * ACTOR_OBS_DIM];
        let mut priv_bf16 = vec![0u16; n * V10_PRIVILEGED_DIM];
        let mut slices_bf16 = EnvStepSlices {
            obs: ObsOutSlices::Bf16 {
                actor_obs: &mut actor_bf16,
                critic_priv: &mut priv_bf16,
            },
            token_ids: &mut tok,
            char_equip_ids: &mut eq,
            action_mask_f32: &mut mask,
            next_actors: &mut next_actors,
            rewards: &mut rewards,
            dones: &mut dones,
            winners: &mut winners,
            finished_rounds: &mut fin_rounds,
            finished_focus_seat: &mut fin_focus,
            cur_rounds: &mut cur_rounds,
            cur_hp_diff_p0: &mut cur_hp,
            cur_char_alive_bits: &mut cur_alive,
            finished_hp_diff_p0: &mut fin_hp,
            finished_char_alive_bits: &mut fin_alive,
            opp_hand_ids: None,
            my_deck_ids: None,
            cur_nrs_packed: None,
            finished_first_ko_who: None,
            finished_first_ko_round: None,
            finished_slice_id: None,
            my_pile_bag_ids: None,
            opp_played_bag_ids: None,
        };
        env.encode_all_into_slices(&mut slices_bf16);
        assert!(priv_bf16.iter().any(|&b| b != 0));
    }

    #[test]
    fn v12_schema_batch_env_encodes_3220_tok128_and_bags() {
        let n = 4usize;
        let pool = DeckPool::builtin_meta();
        let mut env = RustBatchEnv::with_decks(n, 20261212, 0.0, pool, 0.0);
        env.set_schema_version(V12_SCHEMA_VERSION).unwrap();
        assert_eq!(env.schema_version(), 12);
        assert_eq!(env.actor_obs_dim(), V12_ACTOR_OBS_DIM);
        assert_eq!(env.num_entity_tokens(), V12_NUM_ENTITY_TOKENS);
        assert_eq!(env.priv_dim(), V12_PRIVILEGED_DIM);

        let mut actor_f32 = vec![1.0f32; n * V12_ACTOR_OBS_DIM];
        let mut priv_f32 = vec![0.0f32; n * V12_PRIVILEGED_DIM];
        let mut tok = vec![7i32; n * V12_NUM_ENTITY_TOKENS];
        let mut eq = vec![0i32; n * CHAR_EQUIP_SLOTS];
        let mut mask = vec![0.0f32; n * ACTION_SPACE_SIZE];
        let mut next_actors = vec![0u8; n];
        let mut rewards = vec![0.0f32; n];
        let mut dones = vec![0u8; n];
        let mut winners = vec![0u8; n];
        let mut fin_rounds = vec![0u16; n];
        let mut fin_focus = vec![0u8; n];
        let mut cur_rounds = vec![0u16; n];
        let mut cur_hp = vec![0i16; n];
        let mut cur_alive = vec![0u8; n];
        let mut fin_hp = vec![0i16; n];
        let mut fin_alive = vec![0u8; n];
        let mut my_bag = vec![-1i32; n * V12_MY_PILE_BAG_SLOTS];
        let mut opp_bag = vec![-1i32; n * V12_OPP_PLAYED_BAG_SLOTS];

        {
            let mut slices = EnvStepSlices {
                obs: ObsOutSlices::F32 {
                    actor_obs: &mut actor_f32,
                    critic_priv: &mut priv_f32,
                },
                token_ids: &mut tok,
                char_equip_ids: &mut eq,
                action_mask_f32: &mut mask,
                next_actors: &mut next_actors,
                rewards: &mut rewards,
                dones: &mut dones,
                winners: &mut winners,
                finished_rounds: &mut fin_rounds,
                finished_focus_seat: &mut fin_focus,
                cur_rounds: &mut cur_rounds,
                cur_hp_diff_p0: &mut cur_hp,
                cur_char_alive_bits: &mut cur_alive,
                finished_hp_diff_p0: &mut fin_hp,
                finished_char_alive_bits: &mut fin_alive,
                opp_hand_ids: None,
                my_deck_ids: None,
                cur_nrs_packed: None,
                finished_first_ko_who: None,
                finished_first_ko_round: None,
                finished_slice_id: None,
                my_pile_bag_ids: Some(&mut my_bag),
                opp_played_bag_ids: Some(&mut opp_bag),
            };
            env.encode_all_into_slices(&mut slices);
        }
        assert!(actor_f32.iter().all(|v| v.is_finite()));
        for row in tok.as_chunks::<V12_NUM_ENTITY_TOKENS>().0 {
            assert!(
                row[retaim_core::encoder_v12::V12_RESERVED_TOK_START..]
                    .iter()
                    .all(|&t| t == 0)
            );
        }
        for row in actor_f32.as_chunks::<V12_ACTOR_OBS_DIM>().0 {
            let start = V12_GLOBAL_FEAT_DIM
                + retaim_core::encoder_v12::V12_RESERVED_TOK_START * V12_TOKEN_FEAT_DIM;
            assert!(row[start..].iter().all(|&v| v == 0.0));
        }
        assert!(my_bag.iter().all(|&v| v >= 0));
        assert!(my_bag.iter().any(|&v| v > 0));
        assert!(opp_bag.iter().all(|&v| v == 0));

        // Step once with first legal action + BF16 pack check.
        let acts: Vec<usize> = env
            .envs
            .iter()
            .map(|s| s.legal_bits.trailing_zeros() as usize)
            .collect();
        let mut actor_bf16 = vec![0u16; n * V12_ACTOR_OBS_DIM];
        let mut priv_bf16 = vec![0u16; n * V12_PRIVILEGED_DIM];
        let mut slices_bf16 = EnvStepSlices {
            obs: ObsOutSlices::Bf16 {
                actor_obs: &mut actor_bf16,
                critic_priv: &mut priv_bf16,
            },
            token_ids: &mut tok,
            char_equip_ids: &mut eq,
            action_mask_f32: &mut mask,
            next_actors: &mut next_actors,
            rewards: &mut rewards,
            dones: &mut dones,
            winners: &mut winners,
            finished_rounds: &mut fin_rounds,
            finished_focus_seat: &mut fin_focus,
            cur_rounds: &mut cur_rounds,
            cur_hp_diff_p0: &mut cur_hp,
            cur_char_alive_bits: &mut cur_alive,
            finished_hp_diff_p0: &mut fin_hp,
            finished_char_alive_bits: &mut fin_alive,
            opp_hand_ids: None,
            my_deck_ids: None,
            cur_nrs_packed: None,
            finished_first_ko_who: None,
            finished_first_ko_round: None,
            finished_slice_id: None,
            my_pile_bag_ids: Some(&mut my_bag),
            opp_played_bag_ids: Some(&mut opp_bag),
        };
        env.step_range_into_slices(0..n, &acts, &mut slices_bf16);
        assert!(actor_bf16.iter().any(|&b| b != 0));
        assert!(my_bag.iter().all(|&v| v >= 0));
        assert!(opp_bag.iter().all(|&v| v >= 0));
    }

    #[test]
    fn roll_dice_count_perturbation_and_validation() {
        let mut env = RustBatchEnv::paired_eval(2, 42, DeckPool::builtin_v73());
        assert_eq!(env.roll_dice_count(), 8);
        assert!(env.set_roll_dice_count(0).is_err());
        assert!(env.set_roll_dice_count(17).is_err());
        assert!(env.set_roll_dice_count(6).is_ok());
        assert_eq!(env.roll_dice_count(), 6);
        assert_eq!(env.envs[0].game.state.config.roll_dice_count, 6);
        assert_eq!(env.envs[1].game.state.config.roll_dice_count, 6);

        // Advance past Mulligan (choose keep-all preset 68) into Roll phase so 6 dice are rolled.
        let mut step_out = StepBatchOut::new(2);
        let mut actions = [68usize, 68usize];
        for _ in 0..8 {
            if matches!(
                env.envs[0].game.state.phase,
                retaim_core::v2::types::PhaseKind::Roll
            ) {
                break;
            }
            for i in 0..2 {
                let bits = env.envs[i].legal_bits;
                actions[i] = bits.trailing_zeros() as usize;
            }
            env.step_range_into(0..2, &actions, &mut step_out);
        }
        let g0 = &env.envs[0].game;
        assert_eq!(g0.state.phase, retaim_core::v2::types::PhaseKind::Roll);
        let actor = g0.state.current_actor().unwrap_or(0) as usize;
        assert_eq!(
            g0.state.players[actor].dice.total(),
            6,
            "expected 6 rolled dice for active actor in Roll phase"
        );
        assert_eq!(
            g0.state.players[actor ^ 1].dice.total(),
            6,
            "expected 6 rolled dice for opponent in Roll phase"
        );
        // Encoder reports opp_dice_total = roll_dice_count / 16 while opp is in RerollDice.
        assert!((step_out.actor_obs[16] - (6.0 / 16.0)).abs() < 1e-6);
    }

    #[test]
    fn v9_curriculum_mutate_ratio_affects_only_slices_2_and_3() {
        let sorted_pile = |slot: &EnvSlot, seat: usize| -> Vec<u16> {
            let mut v = slot.game.state.players[seat]
                .initial_pile_defs
                .as_slice()
                .to_vec();
            v.sort_unstable();
            v
        };
        let n = 64usize;
        let pool = DeckPool::builtin_v73();
        let focus = DeckPool::builtin_meta();

        // Slice 0 (sharp, exact mirrors): mutate_ratio=1.0 must remain bit-identical to mutate_ratio=0.0.
        let mut s0_a = RustBatchEnv::with_decks(n, 777, 0.0, pool.clone(), 0.0);
        s0_a.configure_v9_curriculum_with_mirror(None, Some([1.0, 0.0, 0.0, 0.0]), 1.0);
        let mut s0_b = RustBatchEnv::with_decks(n, 777, 0.0, pool.clone(), 0.0);
        s0_b.set_mutate_ratio(1.0);
        s0_b.configure_v9_curriculum_with_mirror(None, Some([1.0, 0.0, 0.0, 0.0]), 1.0);
        for (a, b) in s0_a.envs.iter().zip(s0_b.envs.iter()) {
            assert_eq!(a.slice_id, 0);
            assert_eq!(b.slice_id, 0);
            assert_eq!(sorted_pile(a, 0), sorted_pile(b, 0));
            assert_eq!(sorted_pile(a, 1), sorted_pile(b, 1));
            assert_eq!(sorted_pile(b, 0), sorted_pile(b, 1));
        }

        // Slice 1 (SynthDeckV2, incl. exact mirrors): mutate_ratio=1.0 must remain bit-identical.
        let mut s1_a = RustBatchEnv::with_decks(n, 888, 0.0, pool.clone(), 0.0);
        s1_a.configure_v9_curriculum_with_mirror(None, Some([0.0, 1.0, 0.0, 0.0]), 0.0);
        let mut s1_b = RustBatchEnv::with_decks(n, 888, 0.0, pool.clone(), 0.0);
        s1_b.set_mutate_ratio(1.0);
        s1_b.configure_v9_curriculum_with_mirror(None, Some([0.0, 1.0, 0.0, 0.0]), 0.0);
        let mut s1_mirrors = 0usize;
        for (a, b) in s1_a.envs.iter().zip(s1_b.envs.iter()) {
            assert_eq!(a.slice_id, 1);
            assert_eq!(b.slice_id, 1);
            assert_eq!(sorted_pile(a, 0), sorted_pile(b, 0));
            assert_eq!(sorted_pile(a, 1), sorted_pile(b, 1));
            if sorted_pile(b, 0) == sorted_pile(b, 1) {
                s1_mirrors += 1;
            }
        }
        assert!(s1_mirrors > 0, "expected Slice 1 exact mirrors");

        // Slice 2 (Universal quantile band): mutate_ratio=1.0 must mutate decks while preserving chars.
        let mut s2_a = RustBatchEnv::with_decks(n, 999, 0.0, pool.clone(), 0.0);
        s2_a.configure_v9_curriculum_with_mirror(None, Some([0.0, 0.0, 1.0, 0.0]), 0.0);
        let mut s2_b = RustBatchEnv::with_decks(n, 999, 0.0, pool.clone(), 0.0);
        s2_b.set_mutate_ratio(1.0);
        s2_b.configure_v9_curriculum_with_mirror(None, Some([0.0, 0.0, 1.0, 0.0]), 0.0);
        let mut s2_mutated = 0usize;
        for (a, b) in s2_a.envs.iter().zip(s2_b.envs.iter()) {
            assert_eq!(a.slice_id, 2);
            assert_eq!(b.slice_id, 2);
            assert_eq!(
                a.game.state.players[0].initial_char_ids,
                b.game.state.players[0].initial_char_ids
            );
            assert_eq!(
                a.game.state.players[1].initial_char_ids,
                b.game.state.players[1].initial_char_ids
            );
            if sorted_pile(a, 0) != sorted_pile(b, 0) {
                s2_mutated += 1;
            }
            if sorted_pile(a, 1) != sorted_pile(b, 1) {
                s2_mutated += 1;
            }
        }
        assert!(
            s2_mutated > n,
            "expected Slice 2 decks mutated under mutate_ratio=1.0, got {s2_mutated}/{}",
            2 * n
        );

        // Slice 3 (Focus/Cross): focus seat stays unmutated, general opponent receives mutations.
        let mut s3_a = RustBatchEnv::with_focus_decks(
            n,
            1111,
            0.0,
            pool.clone(),
            0.0,
            Some(focus.clone()),
            1.0,
        );
        s3_a.configure_v9_curriculum_with_mirror(None, Some([0.0, 0.0, 0.0, 1.0]), 0.0);
        let mut s3_b = RustBatchEnv::with_focus_decks(n, 1111, 0.0, pool, 0.0, Some(focus), 1.0);
        s3_b.set_mutate_ratio(1.0);
        s3_b.configure_v9_curriculum_with_mirror(None, Some([0.0, 0.0, 0.0, 1.0]), 0.0);
        let mut s3_opp_mutated = 0usize;
        for (a, b) in s3_a.envs.iter().zip(s3_b.envs.iter()) {
            assert_eq!(a.slice_id, 3);
            assert_eq!(b.slice_id, 3);
            assert_eq!(a.focus_seat, b.focus_seat);
            let fs = a.focus_seat as usize;
            let os = fs ^ 1;
            assert_eq!(sorted_pile(a, fs), sorted_pile(b, fs));
            if sorted_pile(a, os) != sorted_pile(b, os) {
                s3_opp_mutated += 1;
            }
        }
        assert!(
            s3_opp_mutated > n / 2,
            "expected Slice 3 general opponent mutated under mutate_ratio=1.0, got {s3_opp_mutated}/{n}"
        );
    }

    #[test]
    fn deck_deskew_default_bit_identical_and_cross_slice_sharp_pairs_with_slice0() {
        let n = 32usize;
        let base = DeckPool::builtin_meta();
        let mut skewed_decks = base.decks.clone();
        for (i, d) in skewed_decks.iter_mut().enumerate() {
            d.weight = if i == 0 {
                100.0
            } else if i == 1 {
                50.0
            } else {
                1.0
            };
        }
        let skewed_pool = DeckPool::from_owned("skewed", skewed_decks).unwrap();
        let sharp_pool = DeckPool::builtin_classic();

        // Validation rejects invalid parameters.
        let mut env_val = RustBatchEnv::with_decks(4, 1, 0.0, skewed_pool.clone(), 0.0);
        assert!(env_val.configure_deck_deskew(-0.5, false, 0.0).is_err());
        assert!(env_val.configure_deck_deskew(f32::NAN, false, 0.0).is_err());
        assert!(env_val.configure_deck_deskew(1.0, false, 1.5).is_err());
        assert!(env_val.configure_deck_deskew(1.0, false, -0.1).is_err());

        // Default (1.0, false, 0.0) stays bit-identical to unconfigured v9 curriculum.
        let mut env_base = RustBatchEnv::with_decks(n, 2026_1229, 0.0, skewed_pool.clone(), 0.0);
        env_base.configure_v9_curriculum(Some(sharp_pool.clone()), Some([0.25, 0.25, 0.25, 0.25]));
        let mut env_def = RustBatchEnv::with_decks(n, 2026_1229, 0.0, skewed_pool.clone(), 0.0);
        env_def
            .configure_deck_deskew(1.0, false, 0.0)
            .expect("default deskew");
        env_def.configure_v9_curriculum(Some(sharp_pool.clone()), Some([0.25, 0.25, 0.25, 0.25]));
        for (sa, sb) in env_base.envs.iter().zip(env_def.envs.iter()) {
            assert_eq!(sa.slice_id, sb.slice_id);
            assert_eq!(
                sa.game.state.players[0].initial_char_ids,
                sb.game.state.players[0].initial_char_ids
            );
            assert_eq!(
                sa.game.state.players[1].initial_char_ids,
                sb.game.state.players[1].initial_char_ids
            );
            assert_eq!(
                sa.game.state.players[0].initial_pile_defs.as_slice(),
                sb.game.state.players[0].initial_pile_defs.as_slice()
            );
        }

        // `deck_temp_alpha = 0.5` increases ESS substantially.
        let ess_before = env_def.deck_pool_ess();
        env_def
            .configure_deck_deskew(0.5, false, 0.0)
            .expect("alpha=0.5 deskew");
        let ess_after = env_def.deck_pool_ess();
        assert!(
            ess_after > ess_before * 2.0,
            "expected ESS lift: before={ess_before:.2} after={ess_after:.2}"
        );

        // `cross_slice_sharp_prob = 1.0` pairs Slice 1 and Slice 2 decks against a sharp Slice-0 deck.
        let sharp_teams: Vec<[u32; 3]> = sharp_pool
            .decks
            .iter()
            .map(|d| {
                let mut t = d.characters;
                t.sort_unstable();
                t
            })
            .collect();
        for slice_probs in [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]] {
            let mut env_cross = RustBatchEnv::with_decks(n, 424242, 0.0, skewed_pool.clone(), 0.0);
            env_cross
                .configure_deck_deskew(1.0, false, 1.0)
                .expect("cross_slice_sharp_prob=1.0");
            env_cross.configure_v9_curriculum(Some(sharp_pool.clone()), Some(slice_probs));
            for slot in &env_cross.envs {
                let mut c0 = slot.game.state.players[0]
                    .characters
                    .map(|c| REGISTRY_V2.characters[usize::from(c.def_idx)].official_id);
                let mut c1 = slot.game.state.players[1]
                    .characters
                    .map(|c| REGISTRY_V2.characters[usize::from(c.def_idx)].official_id);
                c0.sort_unstable();
                c1.sort_unstable();
                assert!(
                    sharp_teams.contains(&c0) || sharp_teams.contains(&c1),
                    "expected one seat in slice {} to match sharp_pool",
                    slot.slice_id
                );
            }
        }
    }
}
