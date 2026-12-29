// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Thin, zero-copy PyO3 bridge exposing `retaim-env` (`RustBatchEnv`, deck pools,
// alternating-turn GAE/EOR/HL-Gauss target computation, and Alpha-Beta `Search(d=2)`)
// plus `retaim-core` static LUTs/vocab tables directly to PyTorch.
// Every Rayon/CPU-heavy entrypoint releases the GIL via `py.detach(...)`.

mod blind_search;
mod mps_py;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, NUM_REROLL_PRESETS, PLAY_TARGETS_PER_CARD};
use retaim_core::encoder::{
    ACTIVE_SKILLS_TOK_START, ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS,
    DENSE_VOCAB_SIZE, GLOBAL_CLS_TOK_IDX, GLOBAL_FEAT_DIM, HAND_BANK_FEAT_END,
    HAND_BANK_FEAT_START, MAX_OPP_KNOWN_HAND, MY_CHAR_STATUS_TOK_START, MY_CHARS_TOK_START,
    MY_DECK_SLOTS, MY_DECK_TOK_IDX, MY_HANDS_TOK_START, MY_SUMMONS_TOK_START,
    MY_SUPPORTS_TOK_START, NUM_ENTITY_TOKENS, OPP_CHAR_STATUS_TOK_START, OPP_CHARS_TOK_START,
    OPP_DECK_TOK_IDX, OPP_KNOWN_HAND_TOK_START, OPP_SUMMONS_TOK_START, PRIVILEGED_DIM,
    REGISTER_TOK_IDX, SELECT_CANDS_TOK_START, STATIC_SEM_DIM, TOKEN_FEAT_DIM, VOCAB_SIZE,
    build_dense_to_vocab_lut, build_static_sem_table,
};
use retaim_core::encoder_v10::{
    BUS96_PRIO_FEAT_V10, V10_HISTORY_TOK_START, V10_MY_STANDBY_BURSTS_TOK_START,
    V10_OPP_STANDBY_BURSTS_TOK_START, V10_PRIVILEGED_DIM, V10_SAFETENSORS_DIMS_STR,
    V10_SCHEMA_HASH, V10_SCHEMA_VERSION, encode_observation_f32_mask_with_bits_v10,
};
use retaim_core::encoder_v12::{
    BUS128_PRIO_FEAT_V12, V12_ACTOR_OBS_DIM, V12_CONTEXT_TOKENS, V12_CORE_TOKENS,
    V12_GLOBAL_FEAT_DIM, V12_HISTORY_TOK_START, V12_MY_PILE_BAG_SLOTS, V12_NUM_ENTITY_TOKENS,
    V12_OPP_DECK_TOK_IDX, V12_OPP_KNOWN_HAND_TOK_START, V12_OPP_PLAYED_BAG_SLOTS,
    V12_PRIVILEGED_DIM, V12_RESERVED_TOK_LEN, V12_RESERVED_TOK_START, V12_SAFETENSORS_DIMS_STR,
    V12_SCHEMA_HASH, V12_SCHEMA_VERSION, V12_TOKEN_FEAT_DIM,
};
use retaim_core::v2::generated::hooks::{
    DEFAULT_FAST_OP_NUMS, FAST_OP_NUM_SLOTS, FAST_OP_NUMS_LEN,
};
use retaim_core::v2::generated::vocab::{
    CHAR_VOCAB_ID, ENTITY_VOCAB_ID, SKILL_VOCAB_ID, VOCAB_ACTIVE_LEN, VOCAB_HASH,
    VOCAB_PREFIX_HASH, compute_vocab_prefix_hash,
};
use retaim_env::decks::{
    build_mutated_meta_pool, build_unseen_synergy_pool, resolve_deck_pool, resolve_focus_deck_pool,
};
use retaim_env::parse_upstream_field;
use retaim_env::rl_targets::{
    ADV_SCALE_MAX, ADV_SCALE_MIN, EMA_ADV_DECAY, GaeTargetsInput, GaeTargetsOutput, HL_NUM_BINS,
    HL_VMAX, HL_VMIN, compute_gae_eor_hl_targets_full, hl_bin_centers_f32,
};
use retaim_env::vec_env::{EnvStepSlices, ObsOutSlices, RustBatchEnv};
use retaim_env::{ARCH_NAME, SAFETENSORS_DIMS_STR};

/// Validate a caller-provided raw tensor pointer and construct a mutable slice.
///
/// # Safety
/// The caller must guarantee `ptr` points to a contiguous, writable allocation of at least `len`
/// elements of type `T` that remains exclusively borrowed for the duration of this call (e.g. a
/// pinned host PyTorch tensor not concurrently read/written by CUDA DMA).
pub(crate) unsafe fn slice_mut_from_ptr<'a, T>(
    ptr: usize,
    len: usize,
    name: &str,
) -> PyResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr == 0 {
        return Err(PyValueError::new_err(format!("null pointer for `{name}`")));
    }
    let align = std::mem::align_of::<T>();
    if !ptr.is_multiple_of(align) {
        return Err(PyValueError::new_err(format!(
            "unaligned pointer {ptr:#x} for `{name}` (align={align})"
        )));
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "slice byte length overflow for `{name}` (len={len})"
            ))
        })?;
    let _ = byte_len;
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut T, len) })
}

/// Validate a caller-provided raw tensor pointer and construct an immutable slice.
///
/// # Safety
/// The caller must guarantee `ptr` points to a contiguous, readable allocation of at least `len`
/// elements of type `T` that remains valid and unmutated for the duration of this call.
pub(crate) unsafe fn slice_from_ptr<'a, T>(
    ptr: usize,
    len: usize,
    name: &str,
) -> PyResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr == 0 {
        return Err(PyValueError::new_err(format!("null pointer for `{name}`")));
    }
    let align = std::mem::align_of::<T>();
    if !ptr.is_multiple_of(align) {
        return Err(PyValueError::new_err(format!(
            "unaligned pointer {ptr:#x} for `{name}` (align={align})"
        )));
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "slice byte length overflow for `{name}` (len={len})"
            ))
        })?;
    let _ = byte_len;
    Ok(unsafe { std::slice::from_raw_parts(ptr as *const T, len) })
}

/// Exact `EnvStepSlices` pointer bundle passed from Python for zero-copy pinned buffer writes.
#[pyclass]
pub struct StepBufPtrs {
    #[pyo3(get, set)]
    pub count: usize,
    #[pyo3(get, set)]
    pub is_bf16: bool,
    #[pyo3(get, set)]
    pub actor_obs: usize,
    #[pyo3(get, set)]
    pub critic_priv: usize,
    #[pyo3(get, set)]
    pub token_ids: usize,
    #[pyo3(get, set)]
    pub char_equip_ids: usize,
    #[pyo3(get, set)]
    pub action_mask_f32: usize,
    #[pyo3(get, set)]
    pub next_actors: usize,
    #[pyo3(get, set)]
    pub rewards: usize,
    #[pyo3(get, set)]
    pub dones: usize,
    #[pyo3(get, set)]
    pub winners: usize,
    #[pyo3(get, set)]
    pub finished_rounds: usize,
    #[pyo3(get, set)]
    pub finished_focus_seat: usize,
    #[pyo3(get, set)]
    pub cur_rounds: usize,
    #[pyo3(get, set)]
    pub cur_hp_diff_p0: usize,
    #[pyo3(get, set)]
    pub cur_char_alive_bits: usize,
    #[pyo3(get, set)]
    pub finished_hp_diff_p0: usize,
    #[pyo3(get, set)]
    pub finished_char_alive_bits: usize,
    #[pyo3(get, set)]
    pub opp_hand_ids: usize,
    #[pyo3(get, set)]
    pub my_deck_ids: usize,
    #[pyo3(get, set)]
    pub cur_nrs_packed: usize,
    #[pyo3(get, set)]
    pub finished_first_ko_who: usize,
    #[pyo3(get, set)]
    pub finished_first_ko_round: usize,
    #[pyo3(get, set)]
    pub finished_slice_id: usize,
    #[pyo3(get, set)]
    pub priv_dim: usize,
    #[pyo3(get, set)]
    pub my_pile_bag_ids: usize,
    #[pyo3(get, set)]
    pub opp_played_bag_ids: usize,
    #[pyo3(get, set)]
    pub actor_obs_dim: usize,
    #[pyo3(get, set)]
    pub num_entity_tokens: usize,
}

#[pymethods]
impl StepBufPtrs {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        count,
        is_bf16,
        actor_obs,
        critic_priv,
        token_ids,
        char_equip_ids,
        action_mask_f32,
        next_actors,
        rewards,
        dones,
        winners,
        finished_rounds,
        finished_focus_seat,
        cur_rounds,
        cur_hp_diff_p0,
        cur_char_alive_bits,
        finished_hp_diff_p0,
        finished_char_alive_bits,
        opp_hand_ids = 0,
        my_deck_ids = 0,
        cur_nrs_packed = 0,
        finished_first_ko_who = 0,
        finished_first_ko_round = 0,
        finished_slice_id = 0,
        priv_dim = PRIVILEGED_DIM,
        my_pile_bag_ids = 0,
        opp_played_bag_ids = 0,
        actor_obs_dim = ACTOR_OBS_DIM,
        num_entity_tokens = NUM_ENTITY_TOKENS,
    ))]
    fn new(
        count: usize,
        is_bf16: bool,
        actor_obs: usize,
        critic_priv: usize,
        token_ids: usize,
        char_equip_ids: usize,
        action_mask_f32: usize,
        next_actors: usize,
        rewards: usize,
        dones: usize,
        winners: usize,
        finished_rounds: usize,
        finished_focus_seat: usize,
        cur_rounds: usize,
        cur_hp_diff_p0: usize,
        cur_char_alive_bits: usize,
        finished_hp_diff_p0: usize,
        finished_char_alive_bits: usize,
        opp_hand_ids: usize,
        my_deck_ids: usize,
        cur_nrs_packed: usize,
        finished_first_ko_who: usize,
        finished_first_ko_round: usize,
        finished_slice_id: usize,
        priv_dim: usize,
        my_pile_bag_ids: usize,
        opp_played_bag_ids: usize,
        actor_obs_dim: usize,
        num_entity_tokens: usize,
    ) -> Self {
        Self {
            count,
            is_bf16,
            actor_obs,
            critic_priv,
            token_ids,
            char_equip_ids,
            action_mask_f32,
            next_actors,
            rewards,
            dones,
            winners,
            finished_rounds,
            finished_focus_seat,
            cur_rounds,
            cur_hp_diff_p0,
            cur_char_alive_bits,
            finished_hp_diff_p0,
            finished_char_alive_bits,
            opp_hand_ids,
            my_deck_ids,
            cur_nrs_packed,
            finished_first_ko_who,
            finished_first_ko_round,
            finished_slice_id,
            priv_dim,
            my_pile_bag_ids,
            opp_played_bag_ids,
            actor_obs_dim,
            num_entity_tokens,
        }
    }
}

struct SendPtrs {
    count: usize,
    is_bf16: bool,
    actor_obs: usize,
    critic_priv: usize,
    token_ids: usize,
    char_equip_ids: usize,
    action_mask_f32: usize,
    next_actors: usize,
    rewards: usize,
    dones: usize,
    winners: usize,
    finished_rounds: usize,
    finished_focus_seat: usize,
    cur_rounds: usize,
    cur_hp_diff_p0: usize,
    cur_char_alive_bits: usize,
    finished_hp_diff_p0: usize,
    finished_char_alive_bits: usize,
    opp_hand_ids: usize,
    my_deck_ids: usize,
    cur_nrs_packed: usize,
    finished_first_ko_who: usize,
    finished_first_ko_round: usize,
    finished_slice_id: usize,
    priv_dim: usize,
    my_pile_bag_ids: usize,
    opp_played_bag_ids: usize,
    actor_obs_dim: usize,
    num_entity_tokens: usize,
}

impl From<&StepBufPtrs> for SendPtrs {
    fn from(p: &StepBufPtrs) -> Self {
        Self {
            count: p.count,
            is_bf16: p.is_bf16,
            actor_obs: p.actor_obs,
            critic_priv: p.critic_priv,
            token_ids: p.token_ids,
            char_equip_ids: p.char_equip_ids,
            action_mask_f32: p.action_mask_f32,
            next_actors: p.next_actors,
            rewards: p.rewards,
            dones: p.dones,
            winners: p.winners,
            finished_rounds: p.finished_rounds,
            finished_focus_seat: p.finished_focus_seat,
            cur_rounds: p.cur_rounds,
            cur_hp_diff_p0: p.cur_hp_diff_p0,
            cur_char_alive_bits: p.cur_char_alive_bits,
            finished_hp_diff_p0: p.finished_hp_diff_p0,
            finished_char_alive_bits: p.finished_char_alive_bits,
            opp_hand_ids: p.opp_hand_ids,
            my_deck_ids: p.my_deck_ids,
            cur_nrs_packed: p.cur_nrs_packed,
            finished_first_ko_who: p.finished_first_ko_who,
            finished_first_ko_round: p.finished_first_ko_round,
            finished_slice_id: p.finished_slice_id,
            priv_dim: p.priv_dim,
            my_pile_bag_ids: p.my_pile_bag_ids,
            opp_played_bag_ids: p.opp_played_bag_ids,
            actor_obs_dim: p.actor_obs_dim,
            num_entity_tokens: p.num_entity_tokens,
        }
    }
}

impl SendPtrs {
    unsafe fn as_slices<'a>(
        &self,
        expected_priv_dim: usize,
        expected_obs_dim: usize,
        expected_tok_dim: usize,
    ) -> PyResult<EnvStepSlices<'a>> {
        if self.priv_dim != expected_priv_dim {
            return Err(PyValueError::new_err(format!(
                "StepBufPtrs priv_dim mismatch: buf={} env={expected_priv_dim}",
                self.priv_dim
            )));
        }
        if self.actor_obs_dim != expected_obs_dim {
            return Err(PyValueError::new_err(format!(
                "StepBufPtrs actor_obs_dim mismatch: buf={} env={expected_obs_dim}",
                self.actor_obs_dim
            )));
        }
        if self.num_entity_tokens != expected_tok_dim {
            return Err(PyValueError::new_err(format!(
                "StepBufPtrs num_entity_tokens mismatch: buf={} env={expected_tok_dim}",
                self.num_entity_tokens
            )));
        }
        let n = self.count;
        let chk = |dim: usize, label: &str| -> PyResult<usize> {
            n.checked_mul(dim)
                .ok_or_else(|| PyValueError::new_err(format!("count * {label} overflow")))
        };
        let n_obs = chk(expected_obs_dim, "expected_obs_dim")?;
        let n_priv = chk(expected_priv_dim, "expected_priv_dim")?;
        let n_tok = chk(expected_tok_dim, "expected_tok_dim")?;
        let n_eq = chk(CHAR_EQUIP_SLOTS, "CHAR_EQUIP_SLOTS")?;
        let n_mask = chk(ACTION_SPACE_SIZE, "ACTION_SPACE_SIZE")?;
        let obs = if self.is_bf16 {
            ObsOutSlices::Bf16 {
                actor_obs: unsafe { slice_mut_from_ptr(self.actor_obs, n_obs, "actor_obs")? },
                critic_priv: unsafe {
                    slice_mut_from_ptr(self.critic_priv, n_priv, "critic_priv")?
                },
            }
        } else {
            ObsOutSlices::F32 {
                actor_obs: unsafe { slice_mut_from_ptr(self.actor_obs, n_obs, "actor_obs")? },
                critic_priv: unsafe {
                    slice_mut_from_ptr(self.critic_priv, n_priv, "critic_priv")?
                },
            }
        };
        Ok(EnvStepSlices {
            obs,
            token_ids: unsafe { slice_mut_from_ptr(self.token_ids, n_tok, "token_ids")? },
            char_equip_ids: unsafe {
                slice_mut_from_ptr(self.char_equip_ids, n_eq, "char_equip_ids")?
            },
            action_mask_f32: unsafe {
                slice_mut_from_ptr(self.action_mask_f32, n_mask, "action_mask_f32")?
            },
            next_actors: unsafe { slice_mut_from_ptr(self.next_actors, n, "next_actors")? },
            rewards: unsafe { slice_mut_from_ptr(self.rewards, n, "rewards")? },
            dones: unsafe { slice_mut_from_ptr(self.dones, n, "dones")? },
            winners: unsafe { slice_mut_from_ptr(self.winners, n, "winners")? },
            finished_rounds: unsafe {
                slice_mut_from_ptr(self.finished_rounds, n, "finished_rounds")?
            },
            finished_focus_seat: unsafe {
                slice_mut_from_ptr(self.finished_focus_seat, n, "finished_focus_seat")?
            },
            cur_rounds: unsafe { slice_mut_from_ptr(self.cur_rounds, n, "cur_rounds")? },
            cur_hp_diff_p0: unsafe {
                slice_mut_from_ptr(self.cur_hp_diff_p0, n, "cur_hp_diff_p0")?
            },
            cur_char_alive_bits: unsafe {
                slice_mut_from_ptr(self.cur_char_alive_bits, n, "cur_char_alive_bits")?
            },
            finished_hp_diff_p0: unsafe {
                slice_mut_from_ptr(self.finished_hp_diff_p0, n, "finished_hp_diff_p0")?
            },
            finished_char_alive_bits: unsafe {
                slice_mut_from_ptr(self.finished_char_alive_bits, n, "finished_char_alive_bits")?
            },
            opp_hand_ids: if self.opp_hand_ids != 0 {
                let n_oh = chk(retaim_core::encoder::OPP_HAND_SLOTS, "OPP_HAND_SLOTS")?;
                Some(unsafe { slice_mut_from_ptr(self.opp_hand_ids, n_oh, "opp_hand_ids")? })
            } else {
                None
            },
            my_deck_ids: if self.my_deck_ids != 0 {
                let n_md = chk(MY_DECK_SLOTS, "MY_DECK_SLOTS")?;
                Some(unsafe { slice_mut_from_ptr(self.my_deck_ids, n_md, "my_deck_ids")? })
            } else {
                None
            },
            cur_nrs_packed: if self.cur_nrs_packed != 0 {
                Some(unsafe { slice_mut_from_ptr(self.cur_nrs_packed, n, "cur_nrs_packed")? })
            } else {
                None
            },
            finished_first_ko_who: if self.finished_first_ko_who != 0 {
                Some(unsafe {
                    slice_mut_from_ptr(self.finished_first_ko_who, n, "finished_first_ko_who")?
                })
            } else {
                None
            },
            finished_first_ko_round: if self.finished_first_ko_round != 0 {
                Some(unsafe {
                    slice_mut_from_ptr(self.finished_first_ko_round, n, "finished_first_ko_round")?
                })
            } else {
                None
            },
            finished_slice_id: if self.finished_slice_id != 0 {
                Some(unsafe { slice_mut_from_ptr(self.finished_slice_id, n, "finished_slice_id")? })
            } else {
                None
            },
            my_pile_bag_ids: if self.my_pile_bag_ids != 0 {
                let n_mb = chk(V12_MY_PILE_BAG_SLOTS, "V12_MY_PILE_BAG_SLOTS")?;
                Some(unsafe { slice_mut_from_ptr(self.my_pile_bag_ids, n_mb, "my_pile_bag_ids")? })
            } else {
                None
            },
            opp_played_bag_ids: if self.opp_played_bag_ids != 0 {
                let n_ob = chk(V12_OPP_PLAYED_BAG_SLOTS, "V12_OPP_PLAYED_BAG_SLOTS")?;
                Some(unsafe {
                    slice_mut_from_ptr(self.opp_played_bag_ids, n_ob, "opp_played_bag_ids")?
                })
            } else {
                None
            },
        })
    }
}

#[pyclass]
pub struct PyBatchEnv {
    inner: RustBatchEnv,
}

#[pymethods]
impl PyBatchEnv {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        num_envs,
        seed,
        hp_shaping = 0.015,
        decks_path = None,
        mix_random = 0.30,
        mutate_ratio = 0.0,
        focus_decks_path = None,
        focus_ratio = 0.85,
        gamma = 0.999,
        schema_version = 9
    ))]
    fn new(
        num_envs: usize,
        seed: u32,
        hp_shaping: f32,
        decks_path: Option<String>,
        mix_random: f32,
        mutate_ratio: f32,
        focus_decks_path: Option<String>,
        focus_ratio: f32,
        gamma: f32,
        schema_version: u8,
    ) -> PyResult<Self> {
        let deck_pool = resolve_deck_pool(decks_path.as_deref());
        let focus_pool = focus_decks_path.as_deref().map(resolve_focus_deck_pool);
        let mut inner = RustBatchEnv::with_focus_decks(
            num_envs,
            seed,
            hp_shaping,
            deck_pool,
            mix_random,
            focus_pool,
            focus_ratio,
        );
        inner.set_mutate_ratio(mutate_ratio);
        inner.set_gamma(gamma);
        inner
            .set_schema_version(schema_version)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (num_games, seed, decks_path = None, split = "meta", schema_version = 9))]
    fn paired_eval(
        num_games: usize,
        seed: u32,
        decks_path: Option<String>,
        split: &str,
        schema_version: u8,
    ) -> PyResult<Self> {
        let pool = match split {
            "meta" => resolve_deck_pool(decks_path.as_deref()),
            "mutated" => {
                let base_pool = resolve_deck_pool(decks_path.as_deref());
                build_mutated_meta_pool(&base_pool, 314_159)
            }
            "unseen" => build_unseen_synergy_pool(16, 271_828),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown eval split `{other}` (expected meta/mutated/unseen)"
                )));
            }
        };
        let mut inner = RustBatchEnv::paired_eval(num_games, seed, pool);
        inner
            .set_schema_version(schema_version)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (num_games, seed, focus_decks_path, opp_decks_path = None, schema_version = 9))]
    fn paired_focus_eval(
        num_games: usize,
        seed: u32,
        focus_decks_path: &str,
        opp_decks_path: Option<String>,
        schema_version: u8,
    ) -> PyResult<Self> {
        let focus_pool = resolve_focus_deck_pool(focus_decks_path);
        let opp_pool = resolve_deck_pool(opp_decks_path.as_deref());
        let mut inner = RustBatchEnv::paired_focus_eval(num_games, seed, &focus_pool, &opp_pool);
        inner
            .set_schema_version(schema_version)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn set_schema_version(&mut self, schema_version: u8) -> PyResult<()> {
        self.inner
            .set_schema_version(schema_version)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn schema_version(&self) -> u8 {
        self.inner.schema_version()
    }

    #[getter]
    fn priv_dim(&self) -> usize {
        self.inner.priv_dim()
    }

    #[getter]
    fn actor_obs_dim(&self) -> usize {
        self.inner.actor_obs_dim()
    }

    #[getter]
    fn num_entity_tokens(&self) -> usize {
        self.inner.num_entity_tokens()
    }

    /// Set initial dice rolled per round (`1..=16`, default `8`).
    /// Call before stepping (or outside `PhaseKind::Roll`) to avoid mid-roll skew.
    fn set_roll_dice_count(&mut self, roll_dice_count: u8) -> PyResult<()> {
        self.inner
            .set_roll_dice_count(roll_dice_count)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn roll_dice_count(&self) -> u8 {
        self.inner.roll_dice_count()
    }

    fn set_hp_shaping(&mut self, hp_shaping: f32) {
        self.inner.set_hp_shaping(hp_shaping);
    }

    fn set_mutate_ratio(&mut self, mutate_ratio: f32) {
        self.inner.set_mutate_ratio(mutate_ratio);
    }

    fn set_gamma(&mut self, gamma: f32) {
        self.inner.set_gamma(gamma);
    }

    fn set_fast_op_nums(&mut self, values: Vec<i32>) -> PyResult<()> {
        self.inner
            .set_fast_op_nums(&values)
            .map_err(PyValueError::new_err)
    }

    fn patch_fast_op_nums(&mut self, patches: Vec<(usize, i32)>) -> PyResult<()> {
        self.inner
            .patch_fast_op_nums(&patches)
            .map_err(PyValueError::new_err)
    }

    fn reset_fast_op_nums(&mut self) {
        self.inner.reset_fast_op_nums();
    }

    #[pyo3(signature = (sharp_decks_path = None, slice_probs = None, sharp_mirror_prob = 0.0))]
    fn configure_v9_curriculum(
        &mut self,
        sharp_decks_path: Option<String>,
        slice_probs: Option<[f32; 4]>,
        sharp_mirror_prob: f32,
    ) -> PyResult<()> {
        if let Some(p) = slice_probs
            && (!p.iter().all(|x| x.is_finite() && *x >= 0.0) || p.iter().sum::<f32>() <= 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "invalid slice_probs {p:?}: must be finite, non-negative, and sum > 0"
            )));
        }
        if !sharp_mirror_prob.is_finite() || !(0.0..=1.0).contains(&sharp_mirror_prob) {
            return Err(PyValueError::new_err(format!(
                "invalid sharp_mirror_prob {sharp_mirror_prob}: must be finite and in [0.0, 1.0]"
            )));
        }
        let sharp_pool = sharp_decks_path
            .as_deref()
            .map(|p| resolve_deck_pool(Some(p)));
        self.inner
            .configure_v9_curriculum_with_mirror(sharp_pool, slice_probs, sharp_mirror_prob);
        Ok(())
    }

    #[pyo3(signature = (deck_temp_alpha = 1.0, min_char_card_floor = false, cross_slice_sharp_prob = 0.0))]
    fn configure_deck_deskew(
        &mut self,
        deck_temp_alpha: f32,
        min_char_card_floor: bool,
        cross_slice_sharp_prob: f32,
    ) -> PyResult<()> {
        self.inner
            .configure_deck_deskew(deck_temp_alpha, min_char_card_floor, cross_slice_sharp_prob)
            .map_err(PyValueError::new_err)
    }

    fn deck_pool_ess(&self) -> f32 {
        self.inner.deck_pool_ess()
    }

    fn enable_lethal_capture(&mut self, cap: usize) {
        self.inner.enable_lethal_capture(cap);
    }

    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    fn deck_source(&self) -> String {
        self.inner.deck_source().to_string()
    }

    fn num_decks(&self) -> usize {
        self.inner.num_decks()
    }

    fn phase_tag(&self, env_idx: usize) -> u8 {
        self.inner.phase_tag(env_idx)
    }

    fn encode_all_into_ptrs(&mut self, py: Python<'_>, ptrs: &StepBufPtrs) -> PyResult<()> {
        let sp = SendPtrs::from(ptrs);
        if sp.count != self.inner.num_envs() {
            return Err(PyValueError::new_err(format!(
                "encode_all count mismatch: buf={} env={}",
                sp.count,
                self.inner.num_envs()
            )));
        }
        let mut slices = unsafe {
            sp.as_slices(
                self.inner.priv_dim(),
                self.inner.actor_obs_dim(),
                self.inner.num_entity_tokens(),
            )?
        };
        let inner = &mut self.inner;
        py.detach(move || {
            inner.encode_all_into_slices(&mut slices);
        });
        Ok(())
    }

    fn reset_range_into_ptrs(
        &mut self,
        py: Python<'_>,
        start: usize,
        end: usize,
        ptrs: &StepBufPtrs,
    ) -> PyResult<()> {
        let sp = SendPtrs::from(ptrs);
        if end < start || end > self.inner.num_envs() || (end - start) != sp.count {
            return Err(PyValueError::new_err(format!(
                "invalid reset_range {start}..{end} for count={} num_envs={}",
                sp.count,
                self.inner.num_envs()
            )));
        }
        let mut slices = unsafe {
            sp.as_slices(
                self.inner.priv_dim(),
                self.inner.actor_obs_dim(),
                self.inner.num_entity_tokens(),
            )?
        };
        let inner = &mut self.inner;
        py.detach(move || {
            inner.reset_range_into_slices(start..end, &mut slices);
        });
        Ok(())
    }

    #[pyo3(signature = (start, end, actions_ptr, actions_is_i64, ptrs))]
    fn step_range_into_ptrs(
        &mut self,
        py: Python<'_>,
        start: usize,
        end: usize,
        actions_ptr: usize,
        actions_is_i64: bool,
        ptrs: &StepBufPtrs,
    ) -> PyResult<()> {
        let sp = SendPtrs::from(ptrs);
        let len = end.saturating_sub(start);
        if end < start || end > self.inner.num_envs() || len != sp.count {
            return Err(PyValueError::new_err(format!(
                "invalid step_range {start}..{end} for count={} num_envs={}",
                sp.count,
                self.inner.num_envs()
            )));
        }
        let actions: Vec<usize> = if actions_is_i64 {
            let s: &[i64] = unsafe { slice_from_ptr(actions_ptr, len, "actions")? };
            s.iter().map(|&a| a.max(0) as usize).collect()
        } else {
            let s: &[i32] = unsafe { slice_from_ptr(actions_ptr, len, "actions")? };
            s.iter().map(|&a| a.max(0) as usize).collect()
        };
        let mut slices = unsafe {
            sp.as_slices(
                self.inner.priv_dim(),
                self.inner.actor_obs_dim(),
                self.inner.num_entity_tokens(),
            )?
        };
        let inner = &mut self.inner;
        py.detach(move || {
            inner.step_range_into_slices(start..end, &actions, &mut slices);
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (start, end, actions_ptr, actions_is_i64, ptrs, argmax_ptr = 0, argmax_is_i64 = false))]
    fn step_range_into_ptrs_with_argmax(
        &mut self,
        py: Python<'_>,
        start: usize,
        end: usize,
        actions_ptr: usize,
        actions_is_i64: bool,
        ptrs: &StepBufPtrs,
        argmax_ptr: usize,
        argmax_is_i64: bool,
    ) -> PyResult<()> {
        let sp = SendPtrs::from(ptrs);
        let len = end.saturating_sub(start);
        if end < start || end > self.inner.num_envs() || len != sp.count {
            return Err(PyValueError::new_err(format!(
                "invalid step_range {start}..{end} for count={} num_envs={}",
                sp.count,
                self.inner.num_envs()
            )));
        }
        let actions: Vec<usize> = if actions_is_i64 {
            let s: &[i64] = unsafe { slice_from_ptr(actions_ptr, len, "actions")? };
            s.iter().map(|&a| a.max(0) as usize).collect()
        } else {
            let s: &[i32] = unsafe { slice_from_ptr(actions_ptr, len, "actions")? };
            s.iter().map(|&a| a.max(0) as usize).collect()
        };
        let argmax: Option<Vec<i32>> = if argmax_ptr != 0 {
            if argmax_is_i64 {
                let s: &[i64] = unsafe { slice_from_ptr(argmax_ptr, len, "argmax")? };
                Some(s.iter().map(|&a| a as i32).collect())
            } else {
                let s: &[i32] = unsafe { slice_from_ptr(argmax_ptr, len, "argmax")? };
                Some(s.to_vec())
            }
        } else {
            None
        };
        let mut slices = unsafe {
            sp.as_slices(
                self.inner.priv_dim(),
                self.inner.actor_obs_dim(),
                self.inner.num_entity_tokens(),
            )?
        };
        let inner = &mut self.inner;
        py.detach(move || {
            inner.step_range_into_slices_with_argmax(
                start..end,
                &actions,
                argmax.as_deref(),
                &mut slices,
            );
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        max_out,
        obs_f32_ptr,
        tok_i32_ptr,
        eq_i32_ptr,
        mask_f32_ptr,
        target_act_i32_ptr,
        my_deck_ids_ptr = 0,
        max_depth = 9,
        max_nodes = 512,
        time_cap_ms = 2,
    ))]
    fn mine_lethal_into_ptrs<'py>(
        &mut self,
        py: Python<'py>,
        max_out: usize,
        obs_f32_ptr: usize,
        tok_i32_ptr: usize,
        eq_i32_ptr: usize,
        mask_f32_ptr: usize,
        target_act_i32_ptr: usize,
        my_deck_ids_ptr: usize,
        max_depth: usize,
        max_nodes: usize,
        time_cap_ms: u64,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use rayon::prelude::*;
        use retaim_core::REGISTRY_V2;
        use retaim_core::action::Action;
        use retaim_core::encoder::{encode_my_deck_ids, encode_observation_f32_mask_with_bits};
        use retaim_core::v2::primitives::ensure_listen_masks;
        use retaim_core::v2::state::WaitingV2;
        use retaim_search::iterative_deepening_lethal_dfs_bounded;

        let schema_version = self.inner.schema_version();
        if schema_version == V12_SCHEMA_VERSION {
            return Err(PyValueError::new_err(
                "mine_lethal_into_ptrs does not yet support schema_version=12 (fixed 2448/96 buffers)",
            ));
        }

        let out_obs =
            unsafe { slice_mut_from_ptr::<f32>(obs_f32_ptr, max_out * ACTOR_OBS_DIM, "obs_f32")? };
        let out_tok = unsafe {
            slice_mut_from_ptr::<i32>(tok_i32_ptr, max_out * NUM_ENTITY_TOKENS, "tok_i32")?
        };
        let out_eq =
            unsafe { slice_mut_from_ptr::<i32>(eq_i32_ptr, max_out * CHAR_EQUIP_SLOTS, "eq_i32")? };
        let out_mask = unsafe {
            slice_mut_from_ptr::<f32>(mask_f32_ptr, max_out * ACTION_SPACE_SIZE, "mask_f32")?
        };
        let out_target_act =
            unsafe { slice_mut_from_ptr::<i32>(target_act_i32_ptr, max_out, "target_act_i32")? };
        let out_my_deck = if my_deck_ids_ptr != 0 {
            Some(unsafe {
                slice_mut_from_ptr::<i32>(my_deck_ids_ptr, max_out * MY_DECK_SLOTS, "my_deck_ids")?
            })
        } else {
            None
        };

        let cands = self.inner.take_lethal_candidates();
        let candidates_seen = cands.len();
        let eff_depth = max_depth.clamp(1, 9);
        let eff_nodes = max_nodes.max(1);
        let eff_time_ms = time_cap_ms.max(1);

        struct MinedRow {
            obs: [f32; ACTOR_OBS_DIM],
            tok: [i32; NUM_ENTITY_TOKENS],
            eq: [i32; CHAR_EQUIP_SLOTS],
            mask: [f32; ACTION_SPACE_SIZE],
            my_deck: [i32; MY_DECK_SLOTS],
            target_act: i32,
        }

        let mined: Vec<MinedRow> = py.detach(move || {
            let reg = &REGISTRY_V2;
            cands
                .into_par_iter()
                .filter_map(|cand| {
                    let actor = cand.game.state.current_actor()? & 1;
                    let opp = usize::from(actor ^ 1);
                    let mut stripped = *cand.game;
                    {
                        let p_opp = &mut stripped.state.players[opp];
                        let mut hidden_uids =
                            Vec::with_capacity(p_opp.hands.len() + p_opp.pile.len());
                        for c in p_opp.hands.as_slice() {
                            hidden_uids.push(c.uid);
                        }
                        for c in p_opp.pile.as_slice() {
                            hidden_uids.push(c.uid);
                        }
                        let kept: Vec<_> = p_opp
                            .attachments
                            .as_slice()
                            .iter()
                            .copied()
                            .filter(|att| !hidden_uids.contains(&att.host_uid))
                            .collect();
                        p_opp.attachments.clear();
                        for att in kept {
                            let _ = p_opp.attachments.push(att);
                        }
                        p_opp.hands.clear();
                        p_opp.pile.clear();
                        p_opp.initial_pile_defs.clear();
                        p_opp.listen_dirty = true;
                    }
                    ensure_listen_masks(reg, &mut stripped.state);

                    if cand.model_argmax < 0 {
                        return None;
                    }
                    let dfs_act = iterative_deepening_lethal_dfs_bounded(
                        reg,
                        &stripped,
                        actor,
                        cand.legal_bits,
                        None,
                        eff_depth,
                        eff_nodes,
                        eff_time_ms,
                    )?;
                    if cand.model_argmax == dfs_act as i32 {
                        return None;
                    }
                    if cand.model_argmax >= 0 {
                        let am_u = cand.model_argmax as usize;
                        if am_u < ACTION_SPACE_SIZE && ((cand.legal_bits >> am_u) & 1) != 0
                            && let Some(alt_act) = Action::from_index(am_u, false)
                        {
                            let mut subs = [0u8; 4];
                            let n_subs = if stripped.has_multi_rl_target_action(reg, actor) {
                                stripped.legal_sub_targets_for_rl_action(reg, actor, am_u, &mut subs)
                            } else {
                                0
                            };
                            let sub_slice: &[u8] = if n_subs >= 1 { &subs[..n_subs] } else { &[0u8] };
                            for &sub in sub_slice {
                                let mut alt = stripped;
                                alt.step_rl_sub(reg, alt_act, sub);
                                if alt.state.is_terminal() && alt.state.winner == actor {
                                    return None;
                                }
                                if !alt.state.is_terminal()
                                    && matches!(alt.state.waiting, WaitingV2::Action { who } if who == actor)
                                    && eff_depth >= 2
                                {
                                    let alt_bits = alt.legal_action_bits(reg);
                                    if alt_bits != 0
                                        && iterative_deepening_lethal_dfs_bounded(
                                            reg,
                                            &alt,
                                            actor,
                                            alt_bits,
                                            None,
                                            (eff_depth - 1).min(8),
                                            eff_nodes,
                                            eff_time_ms,
                                        )
                                        .is_some()
                                    {
                                        return None;
                                    }
                                }
                            }
                        }
                    }

                    // Encode strictly from UNSTRIPPED `cand.game` so public opp hand/pile/tenure stay exact.
                    let mut obs = [0.0f32; ACTOR_OBS_DIM];
                    let mut tok = [0i32; NUM_ENTITY_TOKENS];
                    let mut eq = [0i32; CHAR_EQUIP_SLOTS];
                    let mut mask = [0.0f32; ACTION_SPACE_SIZE];
                    let mut my_deck = [0i32; MY_DECK_SLOTS];
                    if schema_version == V10_SCHEMA_VERSION {
                        let mut priv_tmp = [0.0f32; V10_PRIVILEGED_DIM];
                        encode_observation_f32_mask_with_bits_v10(
                            reg,
                            &cand.game,
                            cand.legal_bits,
                            &mut obs,
                            &mut tok,
                            &mut eq,
                            &mut priv_tmp,
                            &mut mask,
                        );
                    } else {
                        let mut priv_tmp = [0.0f32; PRIVILEGED_DIM];
                        encode_observation_f32_mask_with_bits(
                            reg,
                            &cand.game,
                            cand.legal_bits,
                            &mut obs,
                            &mut tok,
                            &mut eq,
                            &mut priv_tmp,
                            &mut mask,
                        );
                    }
                    encode_my_deck_ids(&cand.game, &mut my_deck);
                    Some(MinedRow {
                        obs,
                        tok,
                        eq,
                        mask,
                        my_deck,
                        target_act: dfs_act as i32,
                    })
                })
                .collect()
        });

        let mined_total = mined.len();
        let written = mined_total.min(max_out);
        for (i, row) in mined.iter().take(written).enumerate() {
            out_obs[i * ACTOR_OBS_DIM..(i + 1) * ACTOR_OBS_DIM].copy_from_slice(&row.obs);
            out_tok[i * NUM_ENTITY_TOKENS..(i + 1) * NUM_ENTITY_TOKENS].copy_from_slice(&row.tok);
            out_eq[i * CHAR_EQUIP_SLOTS..(i + 1) * CHAR_EQUIP_SLOTS].copy_from_slice(&row.eq);
            out_mask[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE].copy_from_slice(&row.mask);
            out_target_act[i] = row.target_act;
        }
        if let Some(md_out) = out_my_deck {
            for (i, row) in mined.iter().take(written).enumerate() {
                md_out[i * MY_DECK_SLOTS..(i + 1) * MY_DECK_SLOTS].copy_from_slice(&row.my_deck);
            }
        }

        let d = pyo3::types::PyDict::new(py);
        d.set_item("candidates_seen", candidates_seen)?;
        d.set_item("mined_total", mined_total)?;
        d.set_item("written", written)?;
        Ok(d)
    }

    #[pyo3(signature = (num_roots, k, actions_ptr, out_ptrs, determinize_seed = 0))]
    fn expand_topk_into_ptrs(
        &self,
        py: Python<'_>,
        num_roots: usize,
        k: usize,
        actions_ptr: usize,
        out_ptrs: &StepBufPtrs,
        determinize_seed: u64,
    ) -> PyResult<()> {
        if !(1..=16).contains(&k) {
            return Err(PyValueError::new_err(format!(
                "expand_topk k must be in 1..=16, got {k}"
            )));
        }
        if num_roots > self.inner.num_envs() {
            return Err(PyValueError::new_err(format!(
                "expand_topk num_roots ({num_roots}) > num_envs ({})",
                self.inner.num_envs()
            )));
        }
        let total = num_roots
            .checked_mul(k)
            .ok_or_else(|| PyValueError::new_err("num_roots * k overflow"))?;
        let sp = SendPtrs::from(out_ptrs);
        if sp.count != total {
            return Err(PyValueError::new_err(format!(
                "expand_topk out_ptrs count mismatch: buf={} expected={total} ({num_roots}*{k})",
                sp.count
            )));
        }
        let actions: &[i64] = unsafe { slice_from_ptr(actions_ptr, total, "actions_i64")? };
        let mut slices = unsafe {
            sp.as_slices(
                self.inner.priv_dim(),
                self.inner.actor_obs_dim(),
                self.inner.num_entity_tokens(),
            )?
        };
        let inner = &self.inner;
        py.detach(move || {
            inner.expand_topk_determinized_into_slices(
                num_roots,
                k,
                actions,
                determinize_seed,
                &mut slices,
            );
        });
        Ok(())
    }

    #[pyo3(signature = (num_roots, k, actions1_ptr, actions2_ptr, out_ptrs, determinize_seed = 0))]
    fn expand_topk_2ply_into_ptrs(
        &self,
        py: Python<'_>,
        num_roots: usize,
        k: usize,
        actions1_ptr: usize,
        actions2_ptr: usize,
        out_ptrs: &StepBufPtrs,
        determinize_seed: u64,
    ) -> PyResult<()> {
        if !(1..=16).contains(&k) {
            return Err(PyValueError::new_err(format!(
                "expand_topk_2ply k must be in 1..=16, got {k}"
            )));
        }
        if num_roots > self.inner.num_envs() {
            return Err(PyValueError::new_err(format!(
                "expand_topk_2ply num_roots ({num_roots}) > num_envs ({})",
                self.inner.num_envs()
            )));
        }
        let total = num_roots
            .checked_mul(k)
            .ok_or_else(|| PyValueError::new_err("num_roots * k overflow"))?;
        let sp = SendPtrs::from(out_ptrs);
        if sp.count != total {
            return Err(PyValueError::new_err(format!(
                "expand_topk_2ply out_ptrs count mismatch: buf={} expected={total} ({num_roots}*{k})",
                sp.count
            )));
        }
        let actions1: &[i64] = unsafe { slice_from_ptr(actions1_ptr, total, "actions1_i64")? };
        let actions2: &[i64] = unsafe { slice_from_ptr(actions2_ptr, total, "actions2_i64")? };
        let mut slices = unsafe {
            sp.as_slices(
                self.inner.priv_dim(),
                self.inner.actor_obs_dim(),
                self.inner.num_entity_tokens(),
            )?
        };
        let inner = &self.inner;
        py.detach(move || {
            inner.expand_topk_2ply_determinized_into_slices(
                num_roots,
                k,
                actions1,
                actions2,
                determinize_seed,
                &mut slices,
            );
        });
        Ok(())
    }

    fn search_actions_masked(
        &self,
        py: Python<'_>,
        depth: u8,
        run_mask: Vec<bool>,
    ) -> PyResult<Vec<i64>> {
        if run_mask.len() != self.inner.num_envs() {
            return Err(PyValueError::new_err(format!(
                "run_mask len {} != num_envs {}",
                run_mask.len(),
                self.inner.num_envs()
            )));
        }
        let inner = &self.inner;
        let out = py.detach(move || inner.search_actions_masked(depth, &run_mask));
        Ok(out.into_iter().map(|a| a as i64).collect())
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    n, t_steps, gamma, gae_lambda, ema_adv_std,
    val_ptr, pwin_ptr, logp_ptr, rew_ptr, done_ptr, winner_ptr, actor_id_ptr,
    learner_mask_ptr, sp_mask_ptr, cur_round_ptr, cur_hp_diff_ptr, cur_alive_ptr,
    fin_hp_diff_ptr, fin_alive_ptr, next_vals_ptr, next_pwins_ptr,
    boot_actors_ptr, boot_rounds_ptr, boot_hp_diff_ptr, boot_alive_ptr,
    packed_targets_ptr, hl_targets_ptr, aux_eor_ko_ptr, aux_char_surv_ptr,
    mg_gae=false, mg_lambda_coarse=0.99, mg_lambda_fine=0.92, stratify_adv_by_sp=false
))]
fn compute_gae_eor_hl_targets_ptrs(
    py: Python<'_>,
    n: usize,
    t_steps: usize,
    gamma: f32,
    gae_lambda: f32,
    ema_adv_std: f32,
    val_ptr: usize,
    pwin_ptr: usize,
    logp_ptr: usize,
    rew_ptr: usize,
    done_ptr: usize,
    winner_ptr: usize,
    actor_id_ptr: usize,
    learner_mask_ptr: usize,
    sp_mask_ptr: usize,
    cur_round_ptr: usize,
    cur_hp_diff_ptr: usize,
    cur_alive_ptr: usize,
    fin_hp_diff_ptr: usize,
    fin_alive_ptr: usize,
    next_vals_ptr: usize,
    next_pwins_ptr: usize,
    boot_actors_ptr: usize,
    boot_rounds_ptr: usize,
    boot_hp_diff_ptr: usize,
    boot_alive_ptr: usize,
    packed_targets_ptr: usize,
    hl_targets_ptr: usize,
    aux_eor_ko_ptr: usize,
    aux_char_surv_ptr: usize,
    mg_gae: bool,
    mg_lambda_coarse: f32,
    mg_lambda_fine: f32,
    stratify_adv_by_sp: bool,
) -> PyResult<Py<PyAny>> {
    let bt = n
        .checked_mul(t_steps)
        .ok_or_else(|| PyValueError::new_err("n * t_steps overflow"))?;
    let bt9 = bt
        .checked_mul(9)
        .ok_or_else(|| PyValueError::new_err("bt * 9 overflow"))?;
    let bthl = bt
        .checked_mul(HL_NUM_BINS)
        .ok_or_else(|| PyValueError::new_err("bt * HL_NUM_BINS overflow"))?;
    let bt2 = bt
        .checked_mul(2)
        .ok_or_else(|| PyValueError::new_err("bt * 2 overflow"))?;
    let bt6 = bt
        .checked_mul(6)
        .ok_or_else(|| PyValueError::new_err("bt * 6 overflow"))?;
    let inp = GaeTargetsInput {
        n,
        t_steps,
        gamma,
        gae_lambda,
        ema_adv_std,
        val_buf: unsafe { slice_from_ptr(val_ptr, bt, "val_buf")? },
        pwin_buf: unsafe { slice_from_ptr(pwin_ptr, bt, "pwin_buf")? },
        logp_buf: unsafe { slice_from_ptr(logp_ptr, bt, "logp_buf")? },
        rew_buf: unsafe { slice_from_ptr(rew_ptr, bt, "rew_buf")? },
        done_buf: unsafe { slice_from_ptr(done_ptr, bt, "done_buf")? },
        winner_buf: unsafe { slice_from_ptr(winner_ptr, bt, "winner_buf")? },
        actor_id_buf: unsafe { slice_from_ptr(actor_id_ptr, bt, "actor_id_buf")? },
        learner_mask_buf: unsafe { slice_from_ptr(learner_mask_ptr, bt, "learner_mask_buf")? },
        sp_mask_buf: unsafe { slice_from_ptr(sp_mask_ptr, bt, "sp_mask_buf")? },
        cur_round_buf: unsafe { slice_from_ptr(cur_round_ptr, bt, "cur_round_buf")? },
        cur_hp_diff_buf: unsafe { slice_from_ptr(cur_hp_diff_ptr, bt, "cur_hp_diff_buf")? },
        cur_alive_buf: unsafe { slice_from_ptr(cur_alive_ptr, bt, "cur_alive_buf")? },
        fin_hp_diff_buf: unsafe { slice_from_ptr(fin_hp_diff_ptr, bt, "fin_hp_diff_buf")? },
        fin_alive_buf: unsafe { slice_from_ptr(fin_alive_ptr, bt, "fin_alive_buf")? },
        next_vals: unsafe { slice_from_ptr(next_vals_ptr, n, "next_vals")? },
        next_pwins: unsafe { slice_from_ptr(next_pwins_ptr, n, "next_pwins")? },
        boot_actors: unsafe { slice_from_ptr(boot_actors_ptr, n, "boot_actors")? },
        boot_rounds: unsafe { slice_from_ptr(boot_rounds_ptr, n, "boot_rounds")? },
        boot_hp_diff: unsafe { slice_from_ptr(boot_hp_diff_ptr, n, "boot_hp_diff")? },
        boot_alive: unsafe { slice_from_ptr(boot_alive_ptr, n, "boot_alive")? },
    };
    let out = GaeTargetsOutput {
        packed_targets: unsafe { slice_mut_from_ptr(packed_targets_ptr, bt9, "packed_targets")? },
        hl_targets: unsafe { slice_mut_from_ptr(hl_targets_ptr, bthl, "hl_targets")? },
        aux_eor_ko: unsafe { slice_mut_from_ptr(aux_eor_ko_ptr, bt2, "aux_eor_ko")? },
        aux_char_surv: unsafe { slice_mut_from_ptr(aux_char_surv_ptr, bt6, "aux_char_surv")? },
    };
    let summary = py.detach(move || {
        compute_gae_eor_hl_targets_full(
            inp,
            out,
            mg_gae,
            mg_lambda_coarse,
            mg_lambda_fine,
            stratify_adv_by_sp,
        )
    });
    let d = pyo3::types::PyDict::new(py);
    d.set_item("ema_adv_std", summary.ema_adv_std)?;
    d.set_item("adv_scale", summary.adv_scale)?;
    d.set_item("pwin_brier", summary.pwin_brier)?;
    d.set_item("adv_std", summary.adv_std)?;
    d.set_item("mc_grounded_frac", summary.mc_grounded_frac)?;
    d.set_item("pwin_brier_mc", summary.pwin_brier_mc)?;
    d.set_item("pwin_brier_boot", summary.pwin_brier_boot)?;
    d.set_item("pwin_brier_mc_r0_2", summary.pwin_brier_mc_r0_2)?;
    d.set_item("pwin_brier_mc_r3p", summary.pwin_brier_mc_r3p)?;
    d.set_item("pwin_log_loss_mc", summary.pwin_log_loss_mc)?;
    d.set_item("adv_mean_s0", summary.adv_mean_s0)?;
    d.set_item("adv_mean_s1", summary.adv_mean_s1)?;
    d.set_item("pwin_bias_s0", summary.pwin_bias_s0)?;
    d.set_item("pwin_bias_s1", summary.pwin_bias_s1)?;
    d.set_item("mc_brier_s0", summary.mc_brier_s0)?;
    d.set_item("mc_brier_s1", summary.mc_brier_s1)?;
    d.set_item("adv_mean_sp", summary.adv_mean_sp)?;
    d.set_item("adv_mean_pfsp", summary.adv_mean_pfsp)?;
    d.set_item("pwin_brier_mc_sp", summary.pwin_brier_mc_sp)?;
    d.set_item("pwin_bias_sp", summary.pwin_bias_sp)?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
fn dense_to_vocab_lut() -> Vec<i32> {
    build_dense_to_vocab_lut()
}

#[pyfunction]
fn static_sem_table() -> Vec<f32> {
    build_static_sem_table()
}

#[pyfunction]
fn static_sem_v9_table() -> Vec<f32> {
    retaim_core::v2::generated::vocab::build_static_sem_v9_table()
}

#[pyfunction]
fn static_sem_v10_table() -> Vec<f32> {
    retaim_core::v2::generated::vocab::build_static_sem_v10_table()
}

#[pyfunction]
fn gts_bus_tables() -> (Vec<f32>, Vec<f32>) {
    retaim_core::v2::gts_bus::build_gts_bus_tables()
}

#[pyfunction]
fn gts_bus_v9_tables() -> (Vec<f32>, Vec<f32>) {
    retaim_core::v2::gts_bus::build_gts_bus_v9_tables()
}

#[pyfunction]
fn gts_bus_v10_tables() -> (Vec<f32>, Vec<f32>) {
    retaim_core::v2::gts_bus::build_gts_bus_v10_tables()
}

#[pyfunction]
fn hl_bin_centers() -> Vec<f32> {
    hl_bin_centers_f32().to_vec()
}

#[pyfunction]
fn upstream_info() -> (String, String) {
    (
        parse_upstream_field("commit"),
        parse_upstream_field("game_version"),
    )
}

#[pyfunction]
fn decode_share_code_chars(share_code: &str) -> PyResult<[u32; 3]> {
    let (chars, _) = retaim_core::share_code::decode_share_code(
        &retaim_core::v2::generated::registry::REGISTRY_V2,
        share_code,
    )
    .map_err(PyValueError::new_err)?;
    Ok(chars)
}

#[pyfunction]
fn decode_share_code_full(share_code: &str) -> PyResult<([u32; 3], [u32; 30])> {
    retaim_core::share_code::decode_share_code(
        &retaim_core::v2::generated::registry::REGISTRY_V2,
        share_code,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn encode_share_code_strict(characters: [u32; 3], cards: [u32; 30]) -> PyResult<String> {
    retaim_core::deck_pool::verify_deck_strict(
        &retaim_core::v2::generated::registry::REGISTRY_V2,
        &characters,
        &cards,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    retaim_core::share_code::encode_share_code(&characters, &cards).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (characters, filter_weapons = true))]
fn legal_cards_for_team(characters: [u32; 3], filter_weapons: bool) -> PyResult<Vec<u32>> {
    use retaim_core::deck_pool::{
        card_required_char_tag, card_required_element, is_obtainable_action_card,
        talent_required_char_id,
    };
    use retaim_core::types::DiceType;
    use retaim_core::v2::types::tag_bit;

    let reg = &retaim_core::v2::generated::registry::REGISTRY_V2;
    let mut team_elems = [DiceType::Unspecified; 3];
    let mut team_tags = [0u128; 3];
    let mut team_weapon_mask = 0u128;
    for (slot, &cid) in characters.iter().enumerate() {
        if characters[..slot].contains(&cid) {
            return Err(PyValueError::new_err(format!(
                "duplicate character {cid} in team"
            )));
        }
        let Some(idx) = reg.find_char(cid) else {
            return Err(PyValueError::new_err(format!(
                "unknown character official_id {cid}"
            )));
        };
        if retaim_core::generated_share_ids::official_to_share_id(cid).is_none() {
            return Err(PyValueError::new_err(format!(
                "unobtainable character official_id {cid}"
            )));
        }
        let ch = &reg.characters[idx as usize];
        team_elems[slot] = DiceType::from_u8(tag_bit::element_from_tags(ch.tags) as u8);
        team_tags[slot] = ch.tags;
        team_weapon_mask |= ch.tags & tag_bit::WEAPON_MASK;
    }

    let mut out = Vec::new();
    for ed in reg.entities {
        if !is_obtainable_action_card(ed) {
            continue;
        }
        if filter_weapons
            && (ed.tags & tag_bit::WEAPON) != 0
            && (ed.tags & tag_bit::WEAPON_MASK & team_weapon_mask) == 0
        {
            continue;
        }
        if let Some(req_char) = talent_required_char_id(ed)
            && !characters.contains(&req_char)
        {
            continue;
        }
        if let Some(req_elem) = card_required_element(ed.official_id)
            && team_elems.iter().filter(|&&e| e == req_elem).count() < 2
        {
            continue;
        }
        if let Some((tbit, _)) = card_required_char_tag(ed.official_id)
            && team_tags.iter().filter(|&&t| (t & tbit) != 0).count() < 2
        {
            continue;
        }
        out.push(ed.official_id);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Return sorted, deduplicated obtainable `(legend_ids, blessing_ids)` straight from `REGISTRY_V2`.
#[pyfunction]
fn singleton_card_ids() -> (Vec<u32>, Vec<u32>) {
    use retaim_core::REGISTRY_V2;
    use retaim_core::deck_pool::is_obtainable_action_card;
    use retaim_core::v2::types::tag_bit;

    let mut legends = Vec::new();
    let mut blessings = Vec::new();
    for ed in REGISTRY_V2.entities {
        if !is_obtainable_action_card(ed) {
            continue;
        }
        if (ed.tags & tag_bit::LEGEND) != 0 {
            legends.push(ed.official_id);
        }
        if (ed.tags & tag_bit::BLESSING) != 0 {
            blessings.push(ed.official_id);
        }
    }
    legends.sort_unstable();
    legends.dedup();
    blessings.sort_unstable();
    blessings.dedup();
    (legends, blessings)
}

/// Return raw embedded `gts_ir_tokens.bin` bytes for `GTS-IR-Net` initialization.
#[pyfunction]
fn gts_ir_tokens_bytes<'py>(py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
    pyo3::types::PyBytes::new(py, retaim_core::v2::gts_ir::gts_ir_raw_bytes())
}

/// Return per-row 64-bit FNV-1a GTS-IR structural hashes (`len == v_act`, index 0 = PAD = 0).
#[pyfunction]
fn gts_ir_row_hashes() -> Vec<u64> {
    retaim_core::v2::gts_ir::gts_ir_row_hashes()
}

/// Compute prefix FNV-1a 64-bit hash over `vocab_id 1..=prefix_len` on `REGISTRY_V2`.
#[pyfunction]
fn vocab_prefix_hash(prefix_len: usize) -> Option<u64> {
    compute_vocab_prefix_hash(&retaim_core::REGISTRY_V2, prefix_len)
}

/// Compute append-only prefix FNV-1a 64-bit hash over `DECK_LEGAL` `threat_bucket`s `<= prefix_len`.
#[pyfunction]
fn compute_threat_bucket_prefix_hash_py(prefix_len: usize) -> Option<u64> {
    retaim_core::v2::generated::vocab::compute_threat_bucket_prefix_hash(
        &retaim_core::REGISTRY_V2,
        prefix_len,
    )
}

/// Compute append-only prefix FNV-1a 64-bit hash over `gts_bus_v9.bin` rows `1..=prefix_len`.
#[pyfunction]
fn compute_gts_bus_v9_prefix_hash_py(prefix_len: usize) -> Option<u64> {
    retaim_core::v2::gts_bus::compute_gts_bus_v9_prefix_hash(prefix_len)
}

/// Compute append-only prefix FNV-1a 64-bit hash over `gts_bus_v10.bin` rows `1..=prefix_len`.
#[pyfunction]
fn compute_gts_bus_v10_prefix_hash_py(prefix_len: usize) -> Option<u64> {
    retaim_core::v2::gts_bus::compute_gts_bus_v10_prefix_hash(prefix_len)
}

/// Return default lifted `FastOpNums` scalar literals table (`len == FAST_OP_NUMS_LEN`).
#[pyfunction]
fn default_fast_op_nums() -> Vec<i32> {
    DEFAULT_FAST_OP_NUMS.to_vec()
}

/// Return metadata tuples for every lifted `FastOpNumSlot`:
/// `(owner_id, skill_id, sub_id, hook_idx, op_idx, op_name, default_val)`.
#[pyfunction]
fn fast_op_num_slots() -> Vec<(u32, u32, u8, u16, u8, &'static str, i32)> {
    FAST_OP_NUM_SLOTS
        .iter()
        .map(|s| {
            (
                s.owner_id,
                s.skill_id,
                s.sub_id,
                s.hook_idx,
                s.op_idx,
                s.op_name,
                s.default_val,
            )
        })
        .collect()
}

/// Return sorted, deduplicated mapping `official_id -> [vocab_id, ...]` across
/// characters, entities, and skills on `REGISTRY_V2`.
#[pyfunction]
fn official_id_vocab_ids() -> std::collections::HashMap<u32, Vec<u16>> {
    use retaim_core::REGISTRY_V2;
    let mut map: std::collections::HashMap<u32, Vec<u16>> = std::collections::HashMap::new();
    for (ci, ch) in REGISTRY_V2.characters.iter().enumerate() {
        map.entry(ch.official_id)
            .or_default()
            .push(CHAR_VOCAB_ID[ci]);
    }
    for (ei, ed) in REGISTRY_V2.entities.iter().enumerate() {
        map.entry(ed.official_id)
            .or_default()
            .push(ENTITY_VOCAB_ID[ei]);
    }
    for (si, sk) in REGISTRY_V2.skills.iter().enumerate() {
        map.entry(sk.official_id)
            .or_default()
            .push(SKILL_VOCAB_ID[si]);
    }
    for vids in map.values_mut() {
        vids.sort_unstable();
        vids.dedup();
    }
    map
}

/// Return obtainable playable character catalog entries:
/// `(char_official_id, element_u8, char_vocab_id, skill_official_ids, talent_card_official_ids)`.
#[pyfunction]
fn playable_char_catalog() -> Vec<(u32, u8, u16, Vec<u32>, Vec<u32>)> {
    use retaim_core::REGISTRY_V2;
    use retaim_core::deck_pool::{is_obtainable_action_card, talent_required_char_id};
    use retaim_core::v2::types::tag_bit;

    let mut talents_by_char: std::collections::HashMap<u32, Vec<u32>> =
        std::collections::HashMap::new();
    for ed in REGISTRY_V2.entities {
        if !is_obtainable_action_card(ed) {
            continue;
        }
        if let Some(req_char) = talent_required_char_id(ed) {
            talents_by_char
                .entry(req_char)
                .or_default()
                .push(ed.official_id);
        }
    }
    for tlist in talents_by_char.values_mut() {
        tlist.sort_unstable();
        tlist.dedup();
    }

    let mut out = Vec::new();
    for (ci, ch) in REGISTRY_V2.characters.iter().enumerate() {
        if !ch.obtainable
            || retaim_core::generated_share_ids::official_to_share_id(ch.official_id).is_none()
        {
            continue;
        }
        let mut sk_ids: Vec<u32> = ch
            .all_skills
            .iter()
            .map(|&si| REGISTRY_V2.skills[si as usize].official_id)
            .collect();
        sk_ids.sort_unstable();
        sk_ids.dedup();
        let talents = talents_by_char.remove(&ch.official_id).unwrap_or_default();
        out.push((
            ch.official_id,
            tag_bit::element_from_tags(ch.tags) as u8,
            CHAR_VOCAB_ID[ci],
            sk_ids,
            talents,
        ));
    }
    out.sort_by_key(|row| row.0);
    out
}

#[pyfunction]
fn bus96_prio_feat_v10() -> Vec<f32> {
    BUS96_PRIO_FEAT_V10.to_vec()
}

#[pyfunction]
fn bus128_prio_feat_v12() -> Vec<f32> {
    BUS128_PRIO_FEAT_V12.to_vec()
}

#[pymodule(gil_used = true)]
fn _retaim_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ARCH_NAME", ARCH_NAME)?;
    m.add("SCHEMA_HASH", retaim_core::generated_schema::SCHEMA_HASH)?;
    m.add("SAFETENSORS_DIMS_STR", SAFETENSORS_DIMS_STR)?;
    m.add("V10_SCHEMA_VERSION", V10_SCHEMA_VERSION)?;
    m.add("V10_PRIVILEGED_DIM", V10_PRIVILEGED_DIM)?;
    m.add("V10_SCHEMA_HASH", V10_SCHEMA_HASH)?;
    m.add("V10_SAFETENSORS_DIMS_STR", V10_SAFETENSORS_DIMS_STR)?;
    m.add(
        "V10_MY_STANDBY_BURSTS_TOK_START",
        V10_MY_STANDBY_BURSTS_TOK_START,
    )?;
    m.add(
        "V10_OPP_STANDBY_BURSTS_TOK_START",
        V10_OPP_STANDBY_BURSTS_TOK_START,
    )?;
    m.add("V10_HISTORY_TOK_START", V10_HISTORY_TOK_START)?;
    m.add("V12_SCHEMA_VERSION", V12_SCHEMA_VERSION)?;
    m.add("V12_ACTOR_OBS_DIM", V12_ACTOR_OBS_DIM)?;
    m.add("V12_GLOBAL_FEAT_DIM", V12_GLOBAL_FEAT_DIM)?;
    m.add("V12_CORE_TOKENS", V12_CORE_TOKENS)?;
    m.add("V12_CONTEXT_TOKENS", V12_CONTEXT_TOKENS)?;
    m.add("V12_NUM_ENTITY_TOKENS", V12_NUM_ENTITY_TOKENS)?;
    m.add("V12_TOKEN_FEAT_DIM", V12_TOKEN_FEAT_DIM)?;
    m.add("V12_PRIVILEGED_DIM", V12_PRIVILEGED_DIM)?;
    m.add("V12_SCHEMA_HASH", V12_SCHEMA_HASH)?;
    m.add("V12_SAFETENSORS_DIMS_STR", V12_SAFETENSORS_DIMS_STR)?;
    m.add("V12_MY_PILE_BAG_SLOTS", V12_MY_PILE_BAG_SLOTS)?;
    m.add("V12_OPP_PLAYED_BAG_SLOTS", V12_OPP_PLAYED_BAG_SLOTS)?;
    m.add("V12_OPP_KNOWN_HAND_TOK_START", V12_OPP_KNOWN_HAND_TOK_START)?;
    m.add("V12_HISTORY_TOK_START", V12_HISTORY_TOK_START)?;
    m.add("V12_OPP_DECK_TOK_IDX", V12_OPP_DECK_TOK_IDX)?;
    m.add("V12_RESERVED_TOK_START", V12_RESERVED_TOK_START)?;
    m.add("V12_RESERVED_TOK_LEN", V12_RESERVED_TOK_LEN)?;
    m.add("VOCAB_HASH_HEX", format!("{VOCAB_HASH:#018x}"))?;
    m.add("VOCAB_ACTIVE_LEN", VOCAB_ACTIVE_LEN)?;
    m.add(
        "VOCAB_PREFIX_HASH_HEX",
        format!("{VOCAB_PREFIX_HASH:#018x}"),
    )?;
    m.add(
        "GTS_IR_SCHEMA_HASH_HEX",
        format!("{:#018x}", retaim_core::v2::gts_ir::gts_ir_schema_hash()),
    )?;
    m.add(
        "THREAT_BUCKET_PREFIX_HASH_HEX",
        format!(
            "{:#018x}",
            retaim_core::v2::generated::vocab::THREAT_BUCKET_PREFIX_HASH
        ),
    )?;
    m.add(
        "GTS_BUS_V9_PREFIX_HASH_HEX",
        format!(
            "{:#018x}",
            retaim_core::v2::gts_bus::gts_bus_v9_prefix_hash()
        ),
    )?;
    m.add(
        "GTS_BUS_V10_PREFIX_HASH_HEX",
        format!(
            "{:#018x}",
            retaim_core::v2::gts_bus::gts_bus_v10_prefix_hash()
        ),
    )?;
    m.add("FAST_OP_NUMS_LEN", FAST_OP_NUMS_LEN)?;
    m.add("ACTOR_OBS_DIM", ACTOR_OBS_DIM)?;
    m.add("GLOBAL_FEAT_DIM", GLOBAL_FEAT_DIM)?;
    m.add("NUM_ENTITY_TOKENS", NUM_ENTITY_TOKENS)?;
    m.add("CORE_TOKENS", CORE_TOKENS)?;
    m.add("CONTEXT_TOKENS", CONTEXT_TOKENS)?;
    m.add("TOKEN_FEAT_DIM", TOKEN_FEAT_DIM)?;
    m.add("CHAR_EQUIP_SLOTS", CHAR_EQUIP_SLOTS)?;
    m.add("PRIVILEGED_DIM", PRIVILEGED_DIM)?;
    m.add("ACTION_SPACE_SIZE", ACTION_SPACE_SIZE)?;
    m.add("NUM_REROLL_PRESETS", NUM_REROLL_PRESETS)?;
    m.add("PLAY_TARGETS_PER_CARD", PLAY_TARGETS_PER_CARD)?;
    m.add("DENSE_VOCAB_SIZE", DENSE_VOCAB_SIZE)?;
    m.add("VOCAB_SIZE", VOCAB_SIZE)?;
    m.add("STATIC_SEM_DIM", STATIC_SEM_DIM)?;
    m.add("GTS_BUS_DIM", retaim_core::v2::gts_bus::GTS_BUS_DIM)?;
    m.add("GLOBAL_CLS_TOK_IDX", GLOBAL_CLS_TOK_IDX)?;
    m.add("MY_CHARS_TOK_START", MY_CHARS_TOK_START)?;
    m.add("OPP_CHARS_TOK_START", OPP_CHARS_TOK_START)?;
    m.add("MY_HANDS_TOK_START", MY_HANDS_TOK_START)?;
    m.add("ACTIVE_SKILLS_TOK_START", ACTIVE_SKILLS_TOK_START)?;
    m.add("MY_SUPPORTS_TOK_START", MY_SUPPORTS_TOK_START)?;
    m.add("MY_SUMMONS_TOK_START", MY_SUMMONS_TOK_START)?;
    m.add("OPP_SUMMONS_TOK_START", OPP_SUMMONS_TOK_START)?;
    m.add("SELECT_CANDS_TOK_START", SELECT_CANDS_TOK_START)?;
    m.add("OPP_DECK_TOK_IDX", OPP_DECK_TOK_IDX)?;
    m.add("MY_DECK_TOK_IDX", MY_DECK_TOK_IDX)?;
    m.add("MY_DECK_SLOTS", MY_DECK_SLOTS)?;
    m.add("MY_CHAR_STATUS_TOK_START", MY_CHAR_STATUS_TOK_START)?;
    m.add("OPP_CHAR_STATUS_TOK_START", OPP_CHAR_STATUS_TOK_START)?;
    m.add(
        "HISTORY_TOK_START",
        retaim_core::generated_schema::HISTORY_TOK_START,
    )?;
    m.add("MAX_HISTORY", retaim_core::v2::rl::MAX_HISTORY)?;
    m.add("REGISTER_TOK_IDX", REGISTER_TOK_IDX)?;
    m.add("OPP_KNOWN_HAND_TOK_START", OPP_KNOWN_HAND_TOK_START)?;
    m.add("MAX_OPP_KNOWN_HAND", MAX_OPP_KNOWN_HAND)?;
    m.add("OPP_HAND_SLOTS", retaim_core::encoder::OPP_HAND_SLOTS)?;
    m.add("HAND_BANK_FEAT_START", HAND_BANK_FEAT_START)?;
    m.add("HAND_BANK_FEAT_END", HAND_BANK_FEAT_END)?;
    m.add("HL_NUM_BINS", HL_NUM_BINS)?;
    m.add("HL_VMIN", HL_VMIN)?;
    m.add("HL_VMAX", HL_VMAX)?;
    m.add("EMA_ADV_DECAY", EMA_ADV_DECAY)?;
    m.add("ADV_SCALE_MIN", ADV_SCALE_MIN)?;
    m.add("ADV_SCALE_MAX", ADV_SCALE_MAX)?;

    m.add("ROOT_BELIEF_STRIDE", retaim_search::ROOT_BELIEF_STRIDE)?;
    m.add("LEAVES_STRIDE", retaim_search::LEAVES_STRIDE)?;
    m.add_class::<StepBufPtrs>()?;
    m.add_class::<PyBatchEnv>()?;
    m.add_class::<blind_search::SearchIoPtrs>()?;
    m.add_class::<blind_search::SearchStepOutPtrs>()?;
    m.add_class::<blind_search::PyBatchBlindSearch>()?;
    m.add_class::<mps_py::PyMpsPrior>()?;
    m.add_function(wrap_pyfunction!(compute_gae_eor_hl_targets_ptrs, m)?)?;
    m.add_function(wrap_pyfunction!(dense_to_vocab_lut, m)?)?;
    m.add_function(wrap_pyfunction!(static_sem_table, m)?)?;
    m.add_function(wrap_pyfunction!(static_sem_v9_table, m)?)?;
    m.add_function(wrap_pyfunction!(static_sem_v10_table, m)?)?;
    m.add_function(wrap_pyfunction!(gts_bus_tables, m)?)?;
    m.add_function(wrap_pyfunction!(gts_bus_v9_tables, m)?)?;
    m.add_function(wrap_pyfunction!(gts_bus_v10_tables, m)?)?;
    m.add_function(wrap_pyfunction!(bus96_prio_feat_v10, m)?)?;
    m.add_function(wrap_pyfunction!(bus128_prio_feat_v12, m)?)?;
    m.add_function(wrap_pyfunction!(hl_bin_centers, m)?)?;
    m.add_function(wrap_pyfunction!(upstream_info, m)?)?;
    m.add_function(wrap_pyfunction!(decode_share_code_chars, m)?)?;
    m.add_function(wrap_pyfunction!(decode_share_code_full, m)?)?;
    m.add_function(wrap_pyfunction!(encode_share_code_strict, m)?)?;
    m.add_function(wrap_pyfunction!(legal_cards_for_team, m)?)?;
    m.add_function(wrap_pyfunction!(singleton_card_ids, m)?)?;
    m.add_function(wrap_pyfunction!(gts_ir_tokens_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(gts_ir_row_hashes, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_prefix_hash, m)?)?;
    m.add_function(wrap_pyfunction!(compute_threat_bucket_prefix_hash_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gts_bus_v9_prefix_hash_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gts_bus_v10_prefix_hash_py, m)?)?;
    m.add_function(wrap_pyfunction!(default_fast_op_nums, m)?)?;
    m.add_function(wrap_pyfunction!(fast_op_num_slots, m)?)?;
    m.add_function(wrap_pyfunction!(official_id_vocab_ids, m)?)?;
    m.add_function(wrap_pyfunction!(playable_char_catalog, m)?)?;
    Ok(())
}
