// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-deadlock, zero-copy cross-game wave-batched blind `SoTree` Expert Iteration engine
// exposed to PyTorch via PyO3.
// - Strictly blind: forces `blind_opp_deck = true` and `evidence = None` (zero hidden-info leak).
// - Zero Burn / zero Proto dependencies.
// - RAII `WorkerGuard` + `Condvar` broker guarantees panic/exception/early-return deadlock safety.
// - Pre-allocated raw-pointer scratch IO (`SearchIoPtrs`) eliminates per-call `PyList` boxing.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::{
    DeckPool, VERIFIED_CHAR_IDS, generate_synergy_deck, mutate_deck, verify_deck_parts,
};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, MY_DECK_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
    encode_actor_f32_mask_with_bits, encode_my_deck_ids, encode_observation_f32_mask_with_bits,
};
use retaim_core::rng::MinStdRng;
use retaim_core::share_code::decode_share_code;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::{GameConfigV2, WaitingV2};
use retaim_env::decks::resolve_deck_pool;
use retaim_search::{
    BeliefSearchConfig, LEAVES_STRIDE, MatchEvalCache, ROOT_BELIEF_STRIDE, SearchEvaluator,
    belief_puct_search_blind_detailed_with_eval_cache,
    belief_puct_search_blind_exit_with_eval_cache,
};

use crate::{slice_from_ptr, slice_mut_from_ptr};

/// Pre-allocated Python-owned scratch buffers for cross-game batched GPU callbacks.
/// Rust writes input tensors strictly while Python callbacks are NOT executing; Python
/// callbacks read `[:bsz]` and write outputs into `out_*[:bsz]` before returning.
#[pyclass]
pub struct SearchIoPtrs {
    #[pyo3(get, set)]
    pub max_batch: usize,
    #[pyo3(get, set)]
    pub in_obs_f32: usize,
    #[pyo3(get, set)]
    pub in_tok_i32: usize,
    #[pyo3(get, set)]
    pub in_eq_i32: usize,
    #[pyo3(get, set)]
    pub in_mask_f32: usize,
    #[pyo3(get, set)]
    pub out_root_f32: usize,
    #[pyo3(get, set)]
    pub out_leaves_f32: usize,
    #[pyo3(get, set)]
    pub out_anchor_act_i32: usize,
    #[pyo3(get, set)]
    pub in_my_deck_i32: usize,
}

#[pymethods]
impl SearchIoPtrs {
    #[new]
    #[pyo3(signature = (
        max_batch,
        in_obs_f32,
        in_tok_i32,
        in_eq_i32,
        in_mask_f32,
        out_root_f32,
        out_leaves_f32,
        out_anchor_act_i32,
        in_my_deck_i32 = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_batch: usize,
        in_obs_f32: usize,
        in_tok_i32: usize,
        in_eq_i32: usize,
        in_mask_f32: usize,
        out_root_f32: usize,
        out_leaves_f32: usize,
        out_anchor_act_i32: usize,
        in_my_deck_i32: usize,
    ) -> Self {
        Self {
            max_batch,
            in_obs_f32,
            in_tok_i32,
            in_eq_i32,
            in_mask_f32,
            out_root_f32,
            out_leaves_f32,
            out_anchor_act_i32,
            in_my_deck_i32,
        }
    }
}

/// Pre-allocated Python-owned output buffers for one `step_search_batch` call (`len == num_envs`).
#[pyclass]
pub struct SearchStepOutPtrs {
    #[pyo3(get, set)]
    pub obs_f32: usize,
    #[pyo3(get, set)]
    pub tok_i32: usize,
    #[pyo3(get, set)]
    pub eq_i32: usize,
    #[pyo3(get, set)]
    pub priv_f32: usize,
    #[pyo3(get, set)]
    pub mask_f32: usize,
    #[pyo3(get, set)]
    pub pi_exit_f32: usize,
    #[pyo3(get, set)]
    pub v_mix_f32: usize,
    #[pyo3(get, set)]
    pub policy_valid_f32: usize,
    #[pyo3(get, set)]
    pub learner_mask_f32: usize,
    #[pyo3(get, set)]
    pub sp_mask_f32: usize,
    #[pyo3(get, set)]
    pub actors_u8: usize,
    #[pyo3(get, set)]
    pub actions_i32: usize,
    #[pyo3(get, set)]
    pub dones_u8: usize,
    #[pyo3(get, set)]
    pub winners_u8: usize,
    #[pyo3(get, set)]
    pub rounds_u16: usize,
    #[pyo3(get, set)]
    pub my_deck_i32: usize,
}

#[pymethods]
impl SearchStepOutPtrs {
    #[new]
    #[pyo3(signature = (
        obs_f32,
        tok_i32,
        eq_i32,
        priv_f32,
        mask_f32,
        pi_exit_f32,
        v_mix_f32,
        policy_valid_f32,
        learner_mask_f32,
        sp_mask_f32,
        actors_u8,
        actions_i32,
        dones_u8,
        winners_u8,
        rounds_u16,
        my_deck_i32 = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        obs_f32: usize,
        tok_i32: usize,
        eq_i32: usize,
        priv_f32: usize,
        mask_f32: usize,
        pi_exit_f32: usize,
        v_mix_f32: usize,
        policy_valid_f32: usize,
        learner_mask_f32: usize,
        sp_mask_f32: usize,
        actors_u8: usize,
        actions_i32: usize,
        dones_u8: usize,
        winners_u8: usize,
        rounds_u16: usize,
        my_deck_i32: usize,
    ) -> Self {
        Self {
            obs_f32,
            tok_i32,
            eq_i32,
            priv_f32,
            mask_f32,
            pi_exit_f32,
            v_mix_f32,
            policy_valid_f32,
            learner_mask_f32,
            sp_mask_f32,
            actors_u8,
            actions_i32,
            dones_u8,
            winners_u8,
            rounds_u16,
            my_deck_i32,
        }
    }
}

struct ResponseSlot<T> {
    state: Mutex<Option<Option<T>>>,
    cv: Condvar,
}

impl<T> ResponseSlot<T> {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(None),
            cv: Condvar::new(),
        })
    }

    fn deliver(&self, val: Option<T>) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *g = Some(val);
        self.cv.notify_one();
    }

    fn wait(&self) -> Option<T> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.is_none() {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.take().flatten()
    }
}

struct RootReq {
    model_id: u8,
    obs: Box<[f32; ACTOR_OBS_DIM]>,
    tok: Box<[i32; NUM_ENTITY_TOKENS]>,
    eq: Box<[i32; CHAR_EQUIP_SLOTS]>,
    mask: Box<[f32; ACTION_SPACE_SIZE]>,
    my_deck: Option<Box<[i32; MY_DECK_SLOTS]>>,
    resp: Arc<ResponseSlot<Vec<f32>>>,
}

struct LeafReq {
    model_id: u8,
    obs: Vec<f32>,
    tok: Vec<i32>,
    eq: Vec<i32>,
    mask: Vec<f32>,
    my_deck: Option<Vec<i32>>,
    bsz: usize,
    resp: Arc<ResponseSlot<Vec<f32>>>,
}

struct AnchorReq {
    obs: Box<[f32; ACTOR_OBS_DIM]>,
    tok: Box<[i32; NUM_ENTITY_TOKENS]>,
    eq: Box<[i32; CHAR_EQUIP_SLOTS]>,
    my_deck: Box<[i32; MY_DECK_SLOTS]>,
    mask: Box<[f32; ACTION_SPACE_SIZE]>,
    resp: Arc<ResponseSlot<i32>>,
}

struct BrokerState {
    root_reqs: Vec<RootReq>,
    leaf_reqs: Vec<LeafReq>,
    anchor_reqs: Vec<AnchorReq>,
    pending_leaf_items: usize,
    worker_wm: usize,
    leaf_wm: usize,
    active_workers: usize,
    aborted: bool,
}

struct BatchEvalBroker {
    state: Mutex<BrokerState>,
    main_cv: Condvar,
}

impl BatchEvalBroker {
    fn new(active_workers: usize) -> Self {
        Self::new_with_watermarks(active_workers, usize::MAX, usize::MAX)
    }

    fn new_with_watermarks(active_workers: usize, worker_wm: usize, leaf_wm: usize) -> Self {
        Self {
            state: Mutex::new(BrokerState {
                root_reqs: Vec::with_capacity(active_workers),
                leaf_reqs: Vec::with_capacity(active_workers),
                anchor_reqs: Vec::with_capacity(active_workers),
                pending_leaf_items: 0,
                worker_wm: worker_wm.max(1),
                leaf_wm: leaf_wm.max(1),
                active_workers,
                aborted: false,
            }),
            main_cv: Condvar::new(),
        }
    }

    fn is_aborted(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).aborted
    }

    fn abort_all(&self) {
        let (roots, leaves, anchors) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.aborted = true;
            st.pending_leaf_items = 0;
            let roots = std::mem::take(&mut st.root_reqs);
            let leaves = std::mem::take(&mut st.leaf_reqs);
            let anchors = std::mem::take(&mut st.anchor_reqs);
            self.main_cv.notify_all();
            (roots, leaves, anchors)
        };
        for r in roots {
            r.resp.deliver(None);
        }
        for l in leaves {
            l.resp.deliver(None);
        }
        for a in anchors {
            a.resp.deliver(None);
        }
    }

    fn submit_root(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        my_deck: Option<&[i32]>,
    ) -> Option<Vec<f32>> {
        self.submit_root_for(0, obs, tok, eq, mask, my_deck)
    }

    fn submit_root_for(
        &self,
        model_id: u8,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        my_deck: Option<&[i32]>,
    ) -> Option<Vec<f32>> {
        let resp = ResponseSlot::new();
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.aborted {
                return None;
            }
            let mut o = Box::new([0.0f32; ACTOR_OBS_DIM]);
            let mut t = Box::new([0i32; NUM_ENTITY_TOKENS]);
            let mut e = Box::new([0i32; CHAR_EQUIP_SLOTS]);
            let mut m = Box::new([0.0f32; ACTION_SPACE_SIZE]);
            o.copy_from_slice(&obs[..ACTOR_OBS_DIM]);
            t.copy_from_slice(&tok[..NUM_ENTITY_TOKENS]);
            e.copy_from_slice(&eq[..CHAR_EQUIP_SLOTS]);
            m.copy_from_slice(&mask[..ACTION_SPACE_SIZE]);
            let md = my_deck.map(|src| {
                let mut buf = Box::new([0i32; MY_DECK_SLOTS]);
                let copy_n = src.len().min(MY_DECK_SLOTS);
                buf[..copy_n].copy_from_slice(&src[..copy_n]);
                buf
            });
            st.root_reqs.push(RootReq {
                model_id,
                obs: o,
                tok: t,
                eq: e,
                mask: m,
                my_deck: md,
                resp: Arc::clone(&resp),
            });
            let pending = st.root_reqs.len() + st.leaf_reqs.len() + st.anchor_reqs.len();
            if pending >= st.active_workers
                || pending >= st.worker_wm
                || st.pending_leaf_items >= st.leaf_wm
                || (st.worker_wm < usize::MAX && pending == 1)
            {
                self.main_cv.notify_one();
            }
        }
        resp.wait()
    }

    fn submit_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
        my_deck: Option<&[i32]>,
    ) -> Option<Vec<f32>> {
        self.submit_leaves_for(0, obs, tok, eq, mask, bsz, my_deck)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_leaves_for(
        &self,
        model_id: u8,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
        my_deck: Option<&[i32]>,
    ) -> Option<Vec<f32>> {
        if bsz == 0 {
            return Some(Vec::new());
        }
        let resp = ResponseSlot::new();
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.aborted {
                return None;
            }
            let md = my_deck.map(|src| src[..bsz * MY_DECK_SLOTS].to_vec());
            st.leaf_reqs.push(LeafReq {
                model_id,
                obs: obs[..bsz * ACTOR_OBS_DIM].to_vec(),
                tok: tok[..bsz * NUM_ENTITY_TOKENS].to_vec(),
                eq: eq[..bsz * CHAR_EQUIP_SLOTS].to_vec(),
                mask: mask[..bsz * ACTION_SPACE_SIZE].to_vec(),
                my_deck: md,
                bsz,
                resp: Arc::clone(&resp),
            });
            st.pending_leaf_items = st.pending_leaf_items.saturating_add(bsz);
            let pending = st.root_reqs.len() + st.leaf_reqs.len() + st.anchor_reqs.len();
            if pending >= st.active_workers
                || pending >= st.worker_wm
                || st.pending_leaf_items >= st.leaf_wm
                || (st.worker_wm < usize::MAX && pending == 1)
            {
                self.main_cv.notify_one();
            }
        }
        resp.wait()
    }

    fn submit_anchor(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: &[i32; MY_DECK_SLOTS],
        mask: &[f32],
    ) -> Option<i32> {
        let resp = ResponseSlot::new();
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.aborted {
                return None;
            }
            let mut o = Box::new([0.0f32; ACTOR_OBS_DIM]);
            let mut t = Box::new([0i32; NUM_ENTITY_TOKENS]);
            let mut e = Box::new([0i32; CHAR_EQUIP_SLOTS]);
            let mut m = Box::new([0.0f32; ACTION_SPACE_SIZE]);
            o.copy_from_slice(&obs[..ACTOR_OBS_DIM]);
            t.copy_from_slice(&tok[..NUM_ENTITY_TOKENS]);
            e.copy_from_slice(&eq[..CHAR_EQUIP_SLOTS]);
            m.copy_from_slice(&mask[..ACTION_SPACE_SIZE]);
            st.anchor_reqs.push(AnchorReq {
                obs: o,
                tok: t,
                eq: e,
                my_deck: Box::new(*my_deck),
                mask: m,
                resp: Arc::clone(&resp),
            });
            let pending = st.root_reqs.len() + st.leaf_reqs.len() + st.anchor_reqs.len();
            if pending >= st.active_workers {
                self.main_cv.notify_one();
            }
        }
        resp.wait()
    }

    fn wait_and_drain(&self) -> (bool, Vec<RootReq>, Vec<LeafReq>, Vec<AnchorReq>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let pending = st.root_reqs.len() + st.leaf_reqs.len() + st.anchor_reqs.len();
            if st.aborted || st.active_workers == 0 || pending >= st.active_workers {
                let done = st.aborted || (st.active_workers == 0 && pending == 0);
                st.pending_leaf_items = 0;
                return (
                    done,
                    std::mem::take(&mut st.root_reqs),
                    std::mem::take(&mut st.leaf_reqs),
                    std::mem::take(&mut st.anchor_reqs),
                );
            }
            st = self.main_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn wait_and_drain_watermark(
        &self,
        coalesce_us: u64,
    ) -> (bool, Vec<RootReq>, Vec<LeafReq>, Vec<AnchorReq>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        loop {
            let pending = st.root_reqs.len() + st.leaf_reqs.len() + st.anchor_reqs.len();
            let hit_wm = pending >= st.active_workers
                || pending >= st.worker_wm
                || st.pending_leaf_items >= st.leaf_wm;
            if st.aborted || st.active_workers == 0 || hit_wm || (waited && pending > 0) {
                let done = st.aborted || (st.active_workers == 0 && pending == 0);
                st.pending_leaf_items = 0;
                return (
                    done,
                    std::mem::take(&mut st.root_reqs),
                    std::mem::take(&mut st.leaf_reqs),
                    std::mem::take(&mut st.anchor_reqs),
                );
            }
            if pending > 0 && coalesce_us > 0 {
                let (new_st, res) = self
                    .main_cv
                    .wait_timeout(st, Duration::from_micros(coalesce_us))
                    .unwrap_or_else(|e| e.into_inner());
                st = new_st;
                if res.timed_out() {
                    waited = true;
                }
            } else {
                waited = false;
                st = self.main_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

struct AbortOnDrop<'a> {
    broker: &'a BatchEvalBroker,
    armed: bool,
}

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.broker.abort_all();
        }
    }
}

struct WorkerGuard<'a> {
    broker: &'a BatchEvalBroker,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.broker.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_workers = st.active_workers.saturating_sub(1);
        let pending = st.root_reqs.len() + st.leaf_reqs.len() + st.anchor_reqs.len();
        if st.active_workers == 0 || pending >= st.active_workers {
            self.broker.main_cv.notify_one();
        }
    }
}

struct QueuedBatchEvaluator<'a> {
    broker: &'a BatchEvalBroker,
}

impl SearchEvaluator for QueuedBatchEvaluator<'_> {
    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        false
    }

    #[inline]
    fn prefers_large_gpu_waves(&self) -> bool {
        true
    }

    fn eval_root_with_belief(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
    ) -> Vec<f32> {
        self.eval_root_with_belief_deck(obs, tok, eq, None, mask)
    }

    fn eval_root_with_belief_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> Vec<f32> {
        if let Some(v) = self.broker.submit_root(obs, tok, eq, mask, my_deck) {
            return v;
        }
        // On broker abort, return uniform masked fallback so `SoTree` exits immediately.
        let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
        let n_leg = mask.iter().filter(|&&m| m > 0.5).count().max(1);
        let lp = -(n_leg as f32).ln();
        for (i, &m) in mask.iter().enumerate() {
            out[i] = if m > 0.5 { lp } else { -1e9 };
        }
        out
    }

    fn eval_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        self.eval_leaves_deck(obs, tok, eq, None, mask, bsz)
    }

    fn eval_leaves_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        if let Some(v) = self.broker.submit_leaves(obs, tok, eq, mask, bsz, my_deck) {
            return v;
        }
        let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
        for r in 0..bsz {
            let mrow = &mask[r * ACTION_SPACE_SIZE..(r + 1) * ACTION_SPACE_SIZE];
            let orow = &mut out[r * LEAVES_STRIDE..(r + 1) * LEAVES_STRIDE];
            let n_leg = mrow.iter().filter(|&&m| m > 0.5).count().max(1);
            let lp = -(n_leg as f32).ln();
            for (i, &m) in mrow.iter().enumerate() {
                orow[i] = if m > 0.5 { lp } else { -1e9 };
            }
        }
        out
    }

    fn eval_leaves_with_oracle(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _priv_v: &[f32],
        _mask: &[f32],
        _bsz: usize,
    ) -> Vec<f32> {
        unreachable!("blind ExIt never evaluates oracle leaves")
    }
}

struct QueuedModelEvaluator<'a> {
    broker: &'a BatchEvalBroker,
    model_id: u8,
}

impl SearchEvaluator for QueuedModelEvaluator<'_> {
    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        false
    }

    #[inline]
    fn prefers_large_gpu_waves(&self) -> bool {
        true
    }

    fn eval_root_with_belief(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
    ) -> Vec<f32> {
        self.eval_root_with_belief_deck(obs, tok, eq, None, mask)
    }

    fn eval_root_with_belief_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> Vec<f32> {
        if let Some(v) = self
            .broker
            .submit_root_for(self.model_id, obs, tok, eq, mask, my_deck)
        {
            return v;
        }
        let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
        let n_leg = mask.iter().filter(|&&m| m > 0.5).count().max(1);
        let lp = -(n_leg as f32).ln();
        for (i, &m) in mask.iter().enumerate() {
            out[i] = if m > 0.5 { lp } else { -1e9 };
        }
        out
    }

    fn eval_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        self.eval_leaves_deck(obs, tok, eq, None, mask, bsz)
    }

    fn eval_leaves_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        if let Some(v) =
            self.broker
                .submit_leaves_for(self.model_id, obs, tok, eq, mask, bsz, my_deck)
        {
            return v;
        }
        let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
        for r in 0..bsz {
            let mrow = &mask[r * ACTION_SPACE_SIZE..(r + 1) * ACTION_SPACE_SIZE];
            let orow = &mut out[r * LEAVES_STRIDE..(r + 1) * LEAVES_STRIDE];
            let n_leg = mrow.iter().filter(|&&m| m > 0.5).count().max(1);
            let lp = -(n_leg as f32).ln();
            for (i, &m) in mrow.iter().enumerate() {
                orow[i] = if m > 0.5 { lp } else { -1e9 };
            }
        }
        out
    }

    fn eval_leaves_with_oracle(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _priv_v: &[f32],
        _mask: &[f32],
        _bsz: usize,
    ) -> Vec<f32> {
        unreachable!("blind paired eval never evaluates oracle leaves")
    }
}

fn parse_deck_arg(item: &Bound<'_, PyAny>) -> PyResult<([u32; 3], [u32; 30])> {
    if let Ok(sc) = item.extract::<String>() {
        let (chars, cards) = decode_share_code(&REGISTRY_V2, &sc).map_err(PyValueError::new_err)?;
        verify_deck_parts(&REGISTRY_V2, &chars, &cards)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        return Ok((chars, cards));
    }
    let (chars_v, cards_v): (Vec<u32>, Vec<u32>) = item.extract()?;
    if chars_v.len() != 3 || cards_v.len() != 30 {
        return Err(PyValueError::new_err(format!(
            "expected (3 chars, 30 cards), got ({}, {})",
            chars_v.len(),
            cards_v.len()
        )));
    }
    let mut chars = [0u32; 3];
    let mut cards = [0u32; 30];
    chars.copy_from_slice(&chars_v);
    cards.copy_from_slice(&cards_v);
    verify_deck_parts(&REGISTRY_V2, &chars, &cards)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((chars, cards))
}

#[inline]
fn advance_forced_states(game: &mut GameV2) -> u128 {
    advance_forced_states_with_hook(game, |_, _| {})
}

#[inline]
fn advance_forced_states_with_hook<F: FnMut(&GameV2, Action)>(
    game: &mut GameV2,
    mut on_step: F,
) -> u128 {
    let reg = &REGISTRY_V2;
    for _ in 0..16 {
        if game.state.is_terminal() {
            return 0;
        }
        let bits = game.legal_action_bits(reg);
        if bits.count_ones() != 1 {
            return bits;
        }
        let only_idx = bits.trailing_zeros() as usize;
        // Defensive guard (currently unreachable because `WaitingV2::Action` also lists `DeclareEnd`).
        if matches!(
            game.state.waiting,
            retaim_core::v2::state::WaitingV2::Action { .. }
        ) {
            let actor = game.state.current_actor().unwrap_or(0);
            let mut subs = [0u8; 4];
            if game.has_multi_rl_target_action(reg, actor)
                && game.legal_sub_targets_for_rl_action(reg, actor, only_idx, &mut subs) > 1
            {
                return bits;
            }
        }
        if let Some(act) = Action::from_index(only_idx, game.state.waiting.is_choose_active()) {
            on_step(game, act);
            game.step_rl(reg, act);
        } else {
            return bits;
        }
    }
    if game.state.is_terminal() {
        0
    } else {
        game.legal_action_bits(reg)
    }
}

#[inline]
fn sample_deck_from_pool(
    pool: &DeckPool,
    mix_random: f32,
    mutate_ratio: f32,
    rng: &mut MinStdRng,
) -> ([u32; 3], [u32; 30]) {
    let u = rng.next_u32() as f32 / 2_147_483_647.0;
    if u < mix_random {
        let d = generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, rng);
        (d.characters, d.cards)
    } else if u < mix_random + mutate_ratio {
        let base = pool.sample(rng);
        let d = mutate_deck(&REGISTRY_V2, base, rng);
        (d.characters, d.cards)
    } else {
        let d = pool.sample(rng);
        (d.characters, d.cards)
    }
}

fn spawn_blind_game(
    pool: &DeckPool,
    mix_random: f32,
    mutate_ratio: f32,
    rng: &mut MinStdRng,
) -> (GameV2, u128) {
    let reg = &REGISTRY_V2;
    for _ in 0..16 {
        let (c0, k0) = sample_deck_from_pool(pool, mix_random, mutate_ratio, rng);
        let (c1, k1) = sample_deck_from_pool(pool, mix_random, mutate_ratio, rng);
        let gseed = rng.next_u32().max(1);
        if let Ok(mut g) = GameV2::new_game(reg, c0, &k0, c1, &k1, GameConfigV2::default(), gseed) {
            let bits = advance_forced_states(&mut g);
            if !g.state.is_terminal() && bits != 0 {
                return (g, bits);
            }
        }
    }
    let d = pool.sample(rng);
    let mut g = GameV2::new_game(
        reg,
        d.characters,
        &d.cards,
        d.characters,
        &d.cards,
        GameConfigV2::default(),
        rng.next_u32().max(1),
    )
    .expect("fallback deck must construct valid GameV2");
    let bits = advance_forced_states(&mut g);
    (g, bits)
}

struct EnvEntry {
    game: GameV2,
    legal_bits: u128,
    cache: MatchEvalCache,
    rng: MinStdRng,
    use_anchor: bool,
    anchor_seat: u8,
    step_counter: u32,
}

struct EnvStepResult {
    obs: [f32; ACTOR_OBS_DIM],
    tok: [i32; NUM_ENTITY_TOKENS],
    eq: [i32; CHAR_EQUIP_SLOTS],
    my_deck: [i32; MY_DECK_SLOTS],
    priv_v: [f32; PRIVILEGED_DIM],
    mask: [f32; ACTION_SPACE_SIZE],
    pi_exit: [f32; ACTION_SPACE_SIZE],
    v_mix: f32,
    policy_valid: f32,
    learner_mask: f32,
    sp_mask: f32,
    actor: u8,
    action: i32,
    done: u8,
    winner: u8,
    rounds: u16,
    used_lethal: bool,
    was_anchor: bool,
}

impl Default for EnvStepResult {
    fn default() -> Self {
        Self {
            obs: [0.0; ACTOR_OBS_DIM],
            tok: [0; NUM_ENTITY_TOKENS],
            eq: [0; CHAR_EQUIP_SLOTS],
            my_deck: [0; MY_DECK_SLOTS],
            priv_v: [0.0; PRIVILEGED_DIM],
            mask: [0.0; ACTION_SPACE_SIZE],
            pi_exit: [0.0; ACTION_SPACE_SIZE],
            v_mix: 0.0,
            policy_valid: 0.0,
            learner_mask: 0.0,
            sp_mask: 0.0,
            actor: 0,
            action: 0,
            done: 0,
            winner: 0,
            rounds: 0,
            used_lethal: false,
            was_anchor: false,
        }
    }
}

impl Default for EnvEntry {
    fn default() -> Self {
        panic!("EnvEntry::default unused")
    }
}

fn sample_action_from_pi(
    pi: &[f32; ACTION_SPACE_SIZE],
    legal_bits: u128,
    temp: f32,
    rng: &mut MinStdRng,
) -> usize {
    let first_legal = legal_bits.trailing_zeros() as usize;
    if temp <= 0.0 {
        let mut best_a = first_legal;
        let mut best_p = -1.0f32;
        let mut scan = legal_bits;
        while scan != 0 {
            let a = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if pi[a] > best_p {
                best_p = pi[a];
                best_a = a;
            }
        }
        return best_a;
    }
    let inv_t = (1.0 / temp.max(0.05)).clamp(0.1, 20.0);
    let mut weights = [0.0f64; ACTION_SPACE_SIZE];
    let mut sum = 0.0f64;
    let mut scan = legal_bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let p = pi[a].max(0.0) as f64;
        let w = if p > 0.0 { p.powf(inv_t as f64) } else { 0.0 };
        weights[a] = w;
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return first_legal;
    }
    let target = (rng.next_u32() as f64 / 2_147_483_647.0) * sum;
    let mut acc = 0.0f64;
    let mut last_legal = first_legal;
    let mut s2 = legal_bits;
    while s2 != 0 {
        let a = s2.trailing_zeros() as usize;
        s2 &= s2 - 1;
        if weights[a] > 0.0 {
            last_legal = a;
            acc += weights[a];
            if acc >= target {
                return a;
            }
        }
    }
    last_legal
}

/// Zero-copy wave-batched blind `SoTree` Expert Iteration environment pool.
#[pyclass]
pub struct PyBatchBlindSearch {
    envs: Vec<EnvEntry>,
    deck_pool: DeckPool,
    mix_random: f32,
    mutate_ratio: f32,
    search_cfg: BeliefSearchConfig,
    c_scale: f32,
    anchor_opp_ratio: f32,
    num_workers: usize,
}

fn choose_greedy_root_action<E: SearchEvaluator + ?Sized>(
    reg: &retaim_core::v2::defs::RegistryV2,
    game: &GameV2,
    eval: &E,
    legal_bits: u128,
) -> (usize, u8) {
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut eq = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [0.0f32; ACTION_SPACE_SIZE];
    let mut my_deck = [0i32; MY_DECK_SLOTS];
    encode_actor_f32_mask_with_bits(
        reg, game, legal_bits, &mut obs, &mut tok, &mut eq, &mut mask,
    );
    encode_my_deck_ids(game, &mut my_deck);
    let row = eval.eval_root_with_belief_deck(&obs, &tok, &eq, Some(&my_deck), &mask);
    let mut best_idx = legal_bits.trailing_zeros() as usize;
    let mut best_lp = f32::NEG_INFINITY;
    let mut scan = legal_bits;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if let Some(&lp) = row.get(a)
            && lp.is_finite()
            && lp > best_lp
        {
            best_lp = lp;
            best_idx = a;
        }
    }
    let mut sub_target = 0u8;
    if matches!(game.state.waiting, WaitingV2::Action { .. })
        && let Some(actor) = game.state.current_actor()
        && game.has_multi_rl_target_action(reg, actor)
    {
        let mut subs = [0u8; 4];
        if game.legal_sub_targets_for_rl_action(reg, actor, best_idx, &mut subs) > 0 {
            sub_target = subs[0];
        }
    }
    (best_idx, sub_target)
}

#[pymethods]
impl PyBatchBlindSearch {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seed = 42,
        decks_path = None,
        mix_random = 0.05,
        mutate_ratio = 0.15,
        num_worlds = 8,
        sims_per_world = 32,
        max_considered_actions = 8,
        c_puct = 1.5,
        c_scale = 1.25,
        max_lethal_depth = 5,
        anchor_opp_ratio = 0.50,
        num_workers = 64,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        seed: u32,
        decks_path: Option<String>,
        mix_random: f32,
        mutate_ratio: f32,
        num_worlds: usize,
        sims_per_world: usize,
        max_considered_actions: usize,
        c_puct: f32,
        c_scale: f32,
        max_lethal_depth: usize,
        anchor_opp_ratio: f32,
        num_workers: usize,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let deck_pool = resolve_deck_pool(decks_path.as_deref());
        let anchor_ratio = anchor_opp_ratio.clamp(0.0, 1.0);
        let mut envs = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let eseed = seed
                .wrapping_mul(1_664_525)
                .wrapping_add((i as u32).wrapping_mul(1_013_904_223))
                .wrapping_add(17)
                .max(1);
            let mut rng = MinStdRng::new(eseed);
            let (game, legal_bits) =
                spawn_blind_game(&deck_pool, mix_random, mutate_ratio, &mut rng);
            let use_anchor = anchor_ratio > 0.0
                && (anchor_ratio >= 1.0
                    || (rng.next_u32() as f32 / 2_147_483_647.0) < anchor_ratio);
            let anchor_seat = (i & 1) as u8;
            envs.push(EnvEntry {
                game,
                legal_bits,
                cache: MatchEvalCache::with_capacity(256),
                rng,
                use_anchor,
                anchor_seat,
                step_counter: 0,
            });
        }
        let search_cfg = BeliefSearchConfig {
            num_worlds: num_worlds.clamp(1, 32),
            sims_per_world: sims_per_world.max(1),
            c_puct,
            max_considered_actions: max_considered_actions.max(2),
            deadline_ms: None,
            blind_opp_deck: true,
            use_opp_oracle_leaf: false,
            disable_def_guard: true,
            max_lethal_depth: max_lethal_depth.min(9),
            ..BeliefSearchConfig::default()
        };
        Ok(Self {
            envs,
            deck_pool,
            mix_random,
            mutate_ratio,
            search_cfg,
            c_scale,
            anchor_opp_ratio: anchor_ratio,
            num_workers: num_workers.clamp(1, num_envs),
        })
    }

    /// Clear all per-env `MatchEvalCache` instances (MUST be called after updating `infer_net` weights).
    fn clear_caches(&mut self) {
        for e in &mut self.envs {
            e.cache.clear();
        }
    }

    /// Desynchronize initial episode phases with random legal moves and auto-resets.
    fn warmup_random(&mut self, py: Python<'_>, steps: usize) {
        let deck_pool = &self.deck_pool;
        let mix_random = self.mix_random;
        let mutate_ratio = self.mutate_ratio;
        let anchor_ratio = self.anchor_opp_ratio;
        let reg = &REGISTRY_V2;
        py.detach(|| {
            for e in &mut self.envs {
                for _ in 0..steps {
                    if e.game.state.is_terminal() || e.legal_bits == 0 {
                        let (g, b) =
                            spawn_blind_game(deck_pool, mix_random, mutate_ratio, &mut e.rng);
                        e.game = g;
                        e.legal_bits = b;
                        e.cache.clear();
                        e.use_anchor = anchor_ratio > 0.0
                            && (anchor_ratio >= 1.0
                                || (e.rng.next_u32() as f32 / 2_147_483_647.0) < anchor_ratio);
                        e.anchor_seat ^= 1;
                    }
                    let n_leg = e.legal_bits.count_ones();
                    let pick = (e.rng.next_u32() % n_leg.max(1)) as usize;
                    let mut scan = e.legal_bits;
                    let mut chosen = scan.trailing_zeros() as usize;
                    for _ in 0..pick {
                        scan &= scan - 1;
                        if scan != 0 {
                            chosen = scan.trailing_zeros() as usize;
                        }
                    }
                    if let Some(act) =
                        Action::from_index(chosen, e.game.state.waiting.is_choose_active())
                    {
                        let actor = e.game.state.current_actor().unwrap_or(0);
                        let mut subs = [0u8; 4];
                        let n_subs = if e.game.has_multi_rl_target_action(reg, actor) {
                            e.game
                                .legal_sub_targets_for_rl_action(reg, actor, chosen, &mut subs)
                        } else {
                            0
                        };
                        if n_subs > 1 {
                            let sub = subs[(e.rng.next_u32() as usize) % n_subs];
                            e.game.step_rl_sub(reg, act, sub);
                        } else {
                            e.game.step_rl(reg, act);
                        }
                    }
                    e.legal_bits = advance_forced_states(&mut e.game);
                    if e.game.state.is_terminal() || e.legal_bits == 0 {
                        let (g, b) =
                            spawn_blind_game(deck_pool, mix_random, mutate_ratio, &mut e.rng);
                        e.game = g;
                        e.legal_bits = b;
                        e.cache.clear();
                        e.use_anchor = anchor_ratio > 0.0
                            && (anchor_ratio >= 1.0
                                || (e.rng.next_u32() as f32 / 2_147_483_647.0) < anchor_ratio);
                        e.anchor_seat ^= 1;
                    }
                }
            }
        });
    }

    /// Execute one batched search step across all `num_envs` concurrently, invoking Python GPU
    /// callbacks with zero-copy pre-allocated scratch buffers (`io_ptrs`) and writing step
    /// outputs directly into `out_ptrs`.
    #[allow(clippy::too_many_arguments)]
    fn step_search_batch<'py>(
        &mut self,
        py: Python<'py>,
        sample_temp: f32,
        eval_root_fn: &Bound<'py, PyAny>,
        eval_leaves_fn: &Bound<'py, PyAny>,
        eval_anchor_fn: &Bound<'py, PyAny>,
        io_ptrs: &SearchIoPtrs,
        out_ptrs: &SearchStepOutPtrs,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let max_batch = io_ptrs.max_batch;
        if max_batch == 0 {
            return Err(PyValueError::new_err("io_ptrs.max_batch must be >= 1"));
        }

        let max_obs = max_batch
            .checked_mul(ACTOR_OBS_DIM)
            .ok_or_else(|| PyValueError::new_err("max_batch * ACTOR_OBS_DIM overflow"))?;
        let max_tok = max_batch
            .checked_mul(NUM_ENTITY_TOKENS)
            .ok_or_else(|| PyValueError::new_err("max_batch * NUM_ENTITY_TOKENS overflow"))?;
        let max_eq = max_batch
            .checked_mul(CHAR_EQUIP_SLOTS)
            .ok_or_else(|| PyValueError::new_err("max_batch * CHAR_EQUIP_SLOTS overflow"))?;
        let max_mask = max_batch
            .checked_mul(ACTION_SPACE_SIZE)
            .ok_or_else(|| PyValueError::new_err("max_batch * ACTION_SPACE_SIZE overflow"))?;
        let max_root = max_batch
            .checked_mul(ROOT_BELIEF_STRIDE)
            .ok_or_else(|| PyValueError::new_err("max_batch * ROOT_BELIEF_STRIDE overflow"))?;
        let max_leaves = max_batch
            .checked_mul(LEAVES_STRIDE)
            .ok_or_else(|| PyValueError::new_err("max_batch * LEAVES_STRIDE overflow"))?;

        // Validate all caller-owned scratch & output slices upfront before spawning threads.
        let in_obs =
            unsafe { slice_mut_from_ptr::<f32>(io_ptrs.in_obs_f32, max_obs, "in_obs_f32") }?;
        let in_tok =
            unsafe { slice_mut_from_ptr::<i32>(io_ptrs.in_tok_i32, max_tok, "in_tok_i32") }?;
        let in_eq = unsafe { slice_mut_from_ptr::<i32>(io_ptrs.in_eq_i32, max_eq, "in_eq_i32") }?;
        let in_mask =
            unsafe { slice_mut_from_ptr::<f32>(io_ptrs.in_mask_f32, max_mask, "in_mask_f32") }?;
        let mut in_my_deck: Option<&mut [i32]> = if io_ptrs.in_my_deck_i32 != 0 {
            let max_md = max_batch
                .checked_mul(MY_DECK_SLOTS)
                .ok_or_else(|| PyValueError::new_err("max_batch * MY_DECK_SLOTS overflow"))?;
            Some(unsafe {
                slice_mut_from_ptr::<i32>(io_ptrs.in_my_deck_i32, max_md, "in_my_deck_i32")
            }?)
        } else {
            None
        };
        let out_root =
            unsafe { slice_from_ptr::<f32>(io_ptrs.out_root_f32, max_root, "out_root_f32") }?;
        let out_leaves =
            unsafe { slice_from_ptr::<f32>(io_ptrs.out_leaves_f32, max_leaves, "out_leaves_f32") }?;
        let out_anchor_act = unsafe {
            slice_from_ptr::<i32>(io_ptrs.out_anchor_act_i32, max_batch, "out_anchor_act_i32")
        }?;

        let chk_n = |dim: usize, label: &str| -> PyResult<usize> {
            n.checked_mul(dim)
                .ok_or_else(|| PyValueError::new_err(format!("num_envs * {label} overflow")))
        };
        let out_obs = unsafe {
            slice_mut_from_ptr::<f32>(
                out_ptrs.obs_f32,
                chk_n(ACTOR_OBS_DIM, "ACTOR_OBS_DIM")?,
                "obs_f32",
            )
        }?;
        let out_tok = unsafe {
            slice_mut_from_ptr::<i32>(
                out_ptrs.tok_i32,
                chk_n(NUM_ENTITY_TOKENS, "NUM_ENTITY_TOKENS")?,
                "tok_i32",
            )
        }?;
        let out_eq = unsafe {
            slice_mut_from_ptr::<i32>(
                out_ptrs.eq_i32,
                chk_n(CHAR_EQUIP_SLOTS, "CHAR_EQUIP_SLOTS")?,
                "eq_i32",
            )
        }?;
        let out_priv = unsafe {
            slice_mut_from_ptr::<f32>(
                out_ptrs.priv_f32,
                chk_n(PRIVILEGED_DIM, "PRIVILEGED_DIM")?,
                "priv_f32",
            )
        }?;
        let out_mask = unsafe {
            slice_mut_from_ptr::<f32>(
                out_ptrs.mask_f32,
                chk_n(ACTION_SPACE_SIZE, "ACTION_SPACE_SIZE")?,
                "mask_f32",
            )
        }?;
        let out_pi = unsafe {
            slice_mut_from_ptr::<f32>(
                out_ptrs.pi_exit_f32,
                chk_n(ACTION_SPACE_SIZE, "ACTION_SPACE_SIZE")?,
                "pi_exit_f32",
            )
        }?;
        let out_vmix = unsafe { slice_mut_from_ptr::<f32>(out_ptrs.v_mix_f32, n, "v_mix_f32") }?;
        let out_pv =
            unsafe { slice_mut_from_ptr::<f32>(out_ptrs.policy_valid_f32, n, "policy_valid_f32") }?;
        let out_lm =
            unsafe { slice_mut_from_ptr::<f32>(out_ptrs.learner_mask_f32, n, "learner_mask_f32") }?;
        let out_sp = unsafe { slice_mut_from_ptr::<f32>(out_ptrs.sp_mask_f32, n, "sp_mask_f32") }?;
        let out_actors = unsafe { slice_mut_from_ptr::<u8>(out_ptrs.actors_u8, n, "actors_u8") }?;
        let out_actions =
            unsafe { slice_mut_from_ptr::<i32>(out_ptrs.actions_i32, n, "actions_i32") }?;
        let out_dones = unsafe { slice_mut_from_ptr::<u8>(out_ptrs.dones_u8, n, "dones_u8") }?;
        let out_winners =
            unsafe { slice_mut_from_ptr::<u8>(out_ptrs.winners_u8, n, "winners_u8") }?;
        let out_rounds =
            unsafe { slice_mut_from_ptr::<u16>(out_ptrs.rounds_u16, n, "rounds_u16") }?;
        let mut out_my_deck: Option<&mut [i32]> = if out_ptrs.my_deck_i32 != 0 {
            let n_md = n
                .checked_mul(MY_DECK_SLOTS)
                .ok_or_else(|| PyValueError::new_err("num_envs * MY_DECK_SLOTS overflow"))?;
            Some(unsafe { slice_mut_from_ptr::<i32>(out_ptrs.my_deck_i32, n_md, "my_deck_i32") }?)
        } else {
            None
        };

        let t0 = Instant::now();
        let n_workers = self.num_workers.clamp(1, n);
        let broker = BatchEvalBroker::new(n_workers);
        let next_idx = AtomicUsize::new(0);
        let mut results: Vec<EnvStepResult> = (0..n).map(|_| EnvStepResult::default()).collect();
        let deck_pool = &self.deck_pool;
        let mix_random = self.mix_random;
        let mutate_ratio = self.mutate_ratio;
        let anchor_ratio = self.anchor_opp_ratio;
        let c_scale = self.c_scale;
        let search_cfg = &self.search_cfg;
        let reg = &REGISTRY_V2;

        // Disjoint mutable slice borrows per env via `Mutex`? Even cleaner: collect `Mutex<&mut EnvEntry>`
        // or use raw slice split via `AtomicUsize`? `Vec<Mutex<(&mut EnvEntry, &mut EnvStepResult)>>`
        // guarantees 100% safe disjoint Rust ownership with zero `unsafe`!
        let tasks: Vec<Mutex<(&mut EnvEntry, &mut EnvStepResult)>> = self
            .envs
            .iter_mut()
            .zip(results.iter_mut())
            .map(|(e, r)| Mutex::new((e, r)))
            .collect();

        let mut root_eval_calls = 0usize;
        let mut leaf_eval_calls = 0usize;
        let mut anchor_eval_calls = 0usize;
        let mut root_eval_items = 0usize;
        let mut leaf_eval_items = 0usize;
        let mut anchor_eval_items = 0usize;
        let mut callback_err: Option<PyErr> = None;

        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                let broker_ref = &broker;
                let tasks_ref = &tasks;
                let next_ref = &next_idx;
                scope.spawn(move || {
                    let _guard = WorkerGuard { broker: broker_ref };
                    let eval = QueuedBatchEvaluator { broker: broker_ref };
                    while !broker_ref.is_aborted() {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let mut cell = tasks_ref[i].lock().unwrap_or_else(|e| e.into_inner());
                        let (env, res) = &mut *cell;
                        if env.game.state.is_terminal() || env.legal_bits == 0 {
                            let (g, b) =
                                spawn_blind_game(deck_pool, mix_random, mutate_ratio, &mut env.rng);
                            env.game = g;
                            env.legal_bits = b;
                            env.cache.clear();
                            env.use_anchor = anchor_ratio > 0.0
                                && (anchor_ratio >= 1.0
                                    || (env.rng.next_u32() as f32 / 2_147_483_647.0)
                                        < anchor_ratio);
                            env.anchor_seat ^= 1;
                            env.step_counter = 0;
                        }
                        let actor = env.game.state.current_actor().unwrap_or(0) & 1;
                        let is_anchor_turn = env.use_anchor && actor == env.anchor_seat;
                        let sp_flag = if env.use_anchor { 0.0 } else { 1.0 };
                        encode_observation_f32_mask_with_bits(
                            reg,
                            &env.game,
                            env.legal_bits,
                            &mut res.obs,
                            &mut res.tok,
                            &mut res.eq,
                            &mut res.priv_v,
                            &mut res.mask,
                        );
                        encode_my_deck_ids(&env.game, &mut res.my_deck);
                        res.actor = actor;
                        res.sp_mask = sp_flag;
                        res.learner_mask = if is_anchor_turn { 0.0 } else { 1.0 };

                        let (chosen_idx, chosen_sub) = if is_anchor_turn {
                            res.was_anchor = true;
                            res.v_mix = 0.0;
                            res.policy_valid = 0.0;
                            let Some(a_raw) = broker_ref.submit_anchor(
                                &res.obs,
                                &res.tok,
                                &res.eq,
                                &res.my_deck,
                                &res.mask,
                            ) else {
                                break;
                            };
                            let cand = a_raw.max(0) as usize;
                            let a = if cand < ACTION_SPACE_SIZE
                                && ((env.legal_bits >> cand) & 1) != 0
                            {
                                cand
                            } else {
                                env.legal_bits.trailing_zeros() as usize
                            };
                            (a, 0)
                        } else {
                            let sseed = env
                                .rng
                                .next_u32()
                                .wrapping_add(env.step_counter.wrapping_mul(1_000_003))
                                .max(1);
                            let target = belief_puct_search_blind_exit_with_eval_cache(
                                reg,
                                &env.game,
                                &eval,
                                search_cfg.clone(),
                                sseed,
                                c_scale,
                                Some(&mut env.cache),
                            );
                            if broker_ref.is_aborted() {
                                break;
                            }
                            res.pi_exit = target.pi_exit;
                            res.v_mix = target.v_mix;
                            res.policy_valid = if target.policy_valid { 1.0 } else { 0.0 };
                            res.used_lethal = target.decision.used_lethal;
                            if target.decision.used_lethal || !target.policy_valid {
                                (target.decision.action_idx, target.decision.sub_target)
                            } else {
                                let a = sample_action_from_pi(
                                    &target.pi_exit,
                                    env.legal_bits,
                                    sample_temp,
                                    &mut env.rng,
                                );
                                let sub = if a == target.decision.action_idx {
                                    target.decision.sub_target
                                } else {
                                    target
                                        .decision
                                        .top_candidates
                                        .iter()
                                        .find(|c| c.action_idx == a && c.visits > 0)
                                        .map_or(0, |c| c.sub_target)
                                };
                                (a, sub)
                            }
                        };

                        let (act_idx, act_sub) = if chosen_idx < ACTION_SPACE_SIZE
                            && ((env.legal_bits >> chosen_idx) & 1) != 0
                        {
                            (chosen_idx, chosen_sub)
                        } else if env.legal_bits != 0 {
                            (env.legal_bits.trailing_zeros() as usize, 0)
                        } else {
                            (IDX_DECLARE_END, 0)
                        };
                        res.action = act_idx as i32;
                        if let Some(act) =
                            Action::from_index(act_idx, env.game.state.waiting.is_choose_active())
                        {
                            env.game.step_rl_sub(reg, act, act_sub);
                        }
                        env.step_counter = env.step_counter.saturating_add(1);
                        env.legal_bits = advance_forced_states(&mut env.game);
                        if env.game.state.is_terminal() || env.legal_bits == 0 {
                            res.done = 1;
                            res.rounds = env.game.state.round;
                            res.winner = match env.game.state.winner {
                                0 => 0,
                                1 => 1,
                                _ => 255,
                            };
                            let (g, b) =
                                spawn_blind_game(deck_pool, mix_random, mutate_ratio, &mut env.rng);
                            env.game = g;
                            env.legal_bits = b;
                            env.cache.clear();
                            env.use_anchor = anchor_ratio > 0.0
                                && (anchor_ratio >= 1.0
                                    || (env.rng.next_u32() as f32 / 2_147_483_647.0)
                                        < anchor_ratio);
                            env.anchor_seat ^= 1;
                            env.step_counter = 0;
                        }
                    }
                });
            }

            // Main thread broker loop: detaches GIL while waiting for workers, re-acquires for GPU callbacks.
            // Guard aborts all blocked workers if the main thread panics inside `std::thread::scope`.
            let mut abort_guard = AbortOnDrop {
                broker: &broker,
                armed: true,
            };
            loop {
                let (done, roots, leaves, anchors) = py.detach(|| broker.wait_and_drain());
                if done && roots.is_empty() && leaves.is_empty() && anchors.is_empty() {
                    break;
                }
                if !roots.is_empty() {
                    let mut off = 0usize;
                    while off < roots.len() {
                        let end = (off + max_batch).min(roots.len());
                        let bsz = end - off;
                        for (j, req) in roots[off..end].iter().enumerate() {
                            in_obs[j * ACTOR_OBS_DIM..(j + 1) * ACTOR_OBS_DIM]
                                .copy_from_slice(&*req.obs);
                            in_tok[j * NUM_ENTITY_TOKENS..(j + 1) * NUM_ENTITY_TOKENS]
                                .copy_from_slice(&*req.tok);
                            in_eq[j * CHAR_EQUIP_SLOTS..(j + 1) * CHAR_EQUIP_SLOTS]
                                .copy_from_slice(&*req.eq);
                            in_mask[j * ACTION_SPACE_SIZE..(j + 1) * ACTION_SPACE_SIZE]
                                .copy_from_slice(&*req.mask);
                            if let Some(md_buf) = in_my_deck.as_deref_mut() {
                                let dst = &mut md_buf[j * MY_DECK_SLOTS..(j + 1) * MY_DECK_SLOTS];
                                if let Some(src) = &req.my_deck {
                                    dst.copy_from_slice(&**src);
                                } else {
                                    dst.fill(0);
                                }
                            }
                        }
                        if let Err(err) = eval_root_fn.call1((bsz,)) {
                            callback_err = Some(err);
                            for req in &roots {
                                req.resp.deliver(None);
                            }
                            for req in &leaves {
                                req.resp.deliver(None);
                            }
                            for req in &anchors {
                                req.resp.deliver(None);
                            }
                            broker.abort_all();
                            break;
                        }
                        root_eval_calls += 1;
                        root_eval_items += bsz;
                        for (j, req) in roots[off..end].iter().enumerate() {
                            let row = out_root
                                [j * ROOT_BELIEF_STRIDE..(j + 1) * ROOT_BELIEF_STRIDE]
                                .to_vec();
                            req.resp.deliver(Some(row));
                        }
                        off = end;
                    }
                    if callback_err.is_some() {
                        break;
                    }
                }
                if !leaves.is_empty() {
                    let mut idx_l = 0usize;
                    let mut abort_from_l = 0usize;
                    let mut aborted_here = false;
                    while idx_l < leaves.len() {
                        // Pack as many worker leaf batches as fit inside `max_batch`.
                        let mut cur_bsz = 0usize;
                        let start_l = idx_l;
                        abort_from_l = start_l;
                        while idx_l < leaves.len() {
                            let req_b = leaves[idx_l].bsz;
                            if req_b > max_batch {
                                callback_err = Some(PyRuntimeError::new_err(format!(
                                    "single worker leaf batch {req_b} exceeds io_ptrs.max_batch {max_batch}"
                                )));
                                aborted_here = true;
                                break;
                            }
                            if cur_bsz > 0 && cur_bsz + req_b > max_batch {
                                break;
                            }
                            let req = &leaves[idx_l];
                            in_obs[cur_bsz * ACTOR_OBS_DIM..(cur_bsz + req_b) * ACTOR_OBS_DIM]
                                .copy_from_slice(&req.obs);
                            in_tok[cur_bsz * NUM_ENTITY_TOKENS
                                ..(cur_bsz + req_b) * NUM_ENTITY_TOKENS]
                                .copy_from_slice(&req.tok);
                            in_eq[cur_bsz * CHAR_EQUIP_SLOTS..(cur_bsz + req_b) * CHAR_EQUIP_SLOTS]
                                .copy_from_slice(&req.eq);
                            in_mask[cur_bsz * ACTION_SPACE_SIZE
                                ..(cur_bsz + req_b) * ACTION_SPACE_SIZE]
                                .copy_from_slice(&req.mask);
                            if let Some(md_buf) = in_my_deck.as_deref_mut() {
                                let dst = &mut md_buf
                                    [cur_bsz * MY_DECK_SLOTS..(cur_bsz + req_b) * MY_DECK_SLOTS];
                                if let Some(src) = &req.my_deck {
                                    dst.copy_from_slice(src);
                                } else {
                                    dst.fill(0);
                                }
                            }
                            cur_bsz += req_b;
                            idx_l += 1;
                        }
                        if aborted_here {
                            break;
                        }
                        if let Err(err) = eval_leaves_fn.call1((cur_bsz,)) {
                            callback_err = Some(err);
                            aborted_here = true;
                            break;
                        }
                        leaf_eval_calls += 1;
                        leaf_eval_items += cur_bsz;
                        let mut row_off = 0usize;
                        for req in &leaves[start_l..idx_l] {
                            let len_out = req.bsz * LEAVES_STRIDE;
                            let slice = out_leaves[row_off..row_off + len_out].to_vec();
                            req.resp.deliver(Some(slice));
                            row_off += len_out;
                        }
                    }
                    if aborted_here {
                        for req in &leaves[abort_from_l..] {
                            req.resp.deliver(None);
                        }
                        for req in &anchors {
                            req.resp.deliver(None);
                        }
                        broker.abort_all();
                        break;
                    }
                }
                if !anchors.is_empty() {
                    let mut off = 0usize;
                    while off < anchors.len() {
                        let end = (off + max_batch).min(anchors.len());
                        let bsz = end - off;
                        for (j, req) in anchors[off..end].iter().enumerate() {
                            in_obs[j * ACTOR_OBS_DIM..(j + 1) * ACTOR_OBS_DIM]
                                .copy_from_slice(&*req.obs);
                            in_tok[j * NUM_ENTITY_TOKENS..(j + 1) * NUM_ENTITY_TOKENS]
                                .copy_from_slice(&*req.tok);
                            in_eq[j * CHAR_EQUIP_SLOTS..(j + 1) * CHAR_EQUIP_SLOTS]
                                .copy_from_slice(&*req.eq);
                            in_mask[j * ACTION_SPACE_SIZE..(j + 1) * ACTION_SPACE_SIZE]
                                .copy_from_slice(&*req.mask);
                            if let Some(md_buf) = in_my_deck.as_deref_mut() {
                                md_buf[j * MY_DECK_SLOTS..(j + 1) * MY_DECK_SLOTS]
                                    .copy_from_slice(&*req.my_deck);
                            }
                        }
                        if let Err(err) = eval_anchor_fn.call1((bsz,)) {
                            callback_err = Some(err);
                            for req in &anchors {
                                req.resp.deliver(None);
                            }
                            broker.abort_all();
                            break;
                        }
                        anchor_eval_calls += 1;
                        anchor_eval_items += bsz;
                        for (j, req) in anchors[off..end].iter().enumerate() {
                            req.resp.deliver(Some(out_anchor_act[j]));
                        }
                        off = end;
                    }
                    if callback_err.is_some() {
                        break;
                    }
                }
            }
            abort_guard.armed = false;
        });

        if let Some(err) = callback_err {
            return Err(err);
        }

        let mut completed_games = 0usize;
        let mut rounds_sum = 0usize;
        let mut learner_steps = 0usize;
        let mut sp_steps = 0usize;
        let mut policy_valid_steps = 0usize;
        let mut lethal_steps = 0usize;
        let mut anchor_steps = 0usize;
        for (i, r) in results.iter().enumerate() {
            out_obs[i * ACTOR_OBS_DIM..(i + 1) * ACTOR_OBS_DIM].copy_from_slice(&r.obs);
            out_tok[i * NUM_ENTITY_TOKENS..(i + 1) * NUM_ENTITY_TOKENS].copy_from_slice(&r.tok);
            out_eq[i * CHAR_EQUIP_SLOTS..(i + 1) * CHAR_EQUIP_SLOTS].copy_from_slice(&r.eq);
            out_priv[i * PRIVILEGED_DIM..(i + 1) * PRIVILEGED_DIM].copy_from_slice(&r.priv_v);
            out_mask[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE].copy_from_slice(&r.mask);
            out_pi[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE].copy_from_slice(&r.pi_exit);
            out_vmix[i] = r.v_mix;
            out_pv[i] = r.policy_valid;
            out_lm[i] = r.learner_mask;
            out_sp[i] = r.sp_mask;
            out_actors[i] = r.actor;
            out_actions[i] = r.action;
            out_dones[i] = r.done;
            out_winners[i] = r.winner;
            out_rounds[i] = r.rounds;
            if let Some(md_out) = out_my_deck.as_deref_mut() {
                md_out[i * MY_DECK_SLOTS..(i + 1) * MY_DECK_SLOTS].copy_from_slice(&r.my_deck);
            }
            if r.done != 0 {
                completed_games += 1;
                rounds_sum += r.rounds as usize;
            }
            if r.learner_mask > 0.5 {
                learner_steps += 1;
            }
            if r.sp_mask > 0.5 {
                sp_steps += 1;
            }
            if r.policy_valid > 0.5 {
                policy_valid_steps += 1;
            }
            if r.used_lethal {
                lethal_steps += 1;
            }
            if r.was_anchor {
                anchor_steps += 1;
            }
        }

        let d = PyDict::new(py);
        d.set_item("completed_games", completed_games)?;
        d.set_item("rounds_sum", rounds_sum)?;
        d.set_item("learner_steps", learner_steps)?;
        d.set_item("sp_steps", sp_steps)?;
        d.set_item("policy_valid_steps", policy_valid_steps)?;
        d.set_item("lethal_steps", lethal_steps)?;
        d.set_item("anchor_steps", anchor_steps)?;
        d.set_item("root_eval_calls", root_eval_calls)?;
        d.set_item("leaf_eval_calls", leaf_eval_calls)?;
        d.set_item("anchor_eval_calls", anchor_eval_calls)?;
        d.set_item("root_eval_items", root_eval_items)?;
        d.set_item("leaf_eval_items", leaf_eval_items)?;
        d.set_item("anchor_eval_items", anchor_eval_items)?;
        d.set_item("search_ms", t0.elapsed().as_secs_f64() * 1000.0)?;
        Ok(d)
    }

    /// Run `2 * M` CRN paired-seat blind SO-ISMCTS games comparing `decks_a[k]` vs `decks_b[k]`
    /// (with optional dual-model callbacks `eval_root_b_fn` / `eval_leaves_b_fn`), using a
    /// deadlock-free watermark-coalesced broker for GPU batch utilization.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        decks_a,
        decks_b,
        eval_root_fn,
        eval_leaves_fn,
        io_ptrs,
        seed = 42,
        num_worlds = 8,
        sims_per_world = 32,
        max_considered_actions = 12,
        c_puct = 1.5,
        max_lethal_depth = 9,
        num_workers = 64,
        eval_root_b_fn = None,
        eval_leaves_b_fn = None,
        worker_wm = 0,
        leaf_wm = 512,
        coalesce_us = 250,
        collect_telemetry = false,
        crn_group_size = 0,
        mps_prior_weight = 0.0,
        mps_prior_path = None,
        roll_dice_count = 8,
        probe_voi = None,
        num_worlds_b = None,
        sims_per_world_b = None,
        disable_def_guard = false,
    ))]
    fn paired_deck_eval<'py>(
        py: Python<'py>,
        decks_a: Vec<Bound<'py, PyAny>>,
        decks_b: Vec<Bound<'py, PyAny>>,
        eval_root_fn: &Bound<'py, PyAny>,
        eval_leaves_fn: &Bound<'py, PyAny>,
        io_ptrs: &SearchIoPtrs,
        seed: u32,
        num_worlds: usize,
        sims_per_world: usize,
        max_considered_actions: usize,
        c_puct: f32,
        max_lethal_depth: usize,
        num_workers: usize,
        eval_root_b_fn: Option<&Bound<'py, PyAny>>,
        eval_leaves_b_fn: Option<&Bound<'py, PyAny>>,
        worker_wm: usize,
        leaf_wm: usize,
        coalesce_us: u64,
        collect_telemetry: bool,
        crn_group_size: usize,
        mps_prior_weight: f32,
        mps_prior_path: Option<String>,
        roll_dice_count: u8,
        probe_voi: Option<bool>,
        num_worlds_b: Option<usize>,
        sims_per_world_b: Option<usize>,
        disable_def_guard: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !(1..=16).contains(&roll_dice_count) {
            return Err(PyValueError::new_err(format!(
                "roll_dice_count must be in 1..=16, got {roll_dice_count}"
            )));
        }
        let sims_a_chk = sims_per_world;
        let sims_b_chk = sims_per_world_b.unwrap_or(sims_per_world);
        if sims_a_chk > 0 && num_worlds == 0 {
            return Err(PyValueError::new_err(
                "num_worlds must be >= 1 when sims_per_world > 0",
            ));
        }
        if sims_b_chk > 0 && num_worlds_b == Some(0) {
            return Err(PyValueError::new_err(
                "num_worlds_b must be >= 1 when sims_per_world_b > 0",
            ));
        }
        let m = decks_a.len();
        if m == 0 || m != decks_b.len() {
            return Err(PyValueError::new_err(format!(
                "decks_a ({m}) and decks_b ({}) must be non-empty and equal length",
                decks_b.len()
            )));
        }
        let dual_model = match (eval_root_b_fn, eval_leaves_b_fn) {
            (Some(_), Some(_)) => true,
            (None, None) => false,
            _ => {
                return Err(PyValueError::new_err(
                    "eval_root_b_fn and eval_leaves_b_fn must both be provided or both be None",
                ));
            }
        };
        let max_batch = io_ptrs.max_batch;
        if max_batch == 0 {
            return Err(PyValueError::new_err("io_ptrs.max_batch must be >= 1"));
        }

        let mut parsed_a = Vec::with_capacity(m);
        let mut parsed_b = Vec::with_capacity(m);
        for item in &decks_a {
            parsed_a.push(parse_deck_arg(item)?);
        }
        for item in &decks_b {
            parsed_b.push(parse_deck_arg(item)?);
        }

        let max_obs = max_batch
            .checked_mul(ACTOR_OBS_DIM)
            .ok_or_else(|| PyValueError::new_err("max_batch * ACTOR_OBS_DIM overflow"))?;
        let max_tok = max_batch
            .checked_mul(NUM_ENTITY_TOKENS)
            .ok_or_else(|| PyValueError::new_err("max_batch * NUM_ENTITY_TOKENS overflow"))?;
        let max_eq = max_batch
            .checked_mul(CHAR_EQUIP_SLOTS)
            .ok_or_else(|| PyValueError::new_err("max_batch * CHAR_EQUIP_SLOTS overflow"))?;
        let max_mask = max_batch
            .checked_mul(ACTION_SPACE_SIZE)
            .ok_or_else(|| PyValueError::new_err("max_batch * ACTION_SPACE_SIZE overflow"))?;
        let max_root = max_batch
            .checked_mul(ROOT_BELIEF_STRIDE)
            .ok_or_else(|| PyValueError::new_err("max_batch * ROOT_BELIEF_STRIDE overflow"))?;
        let max_leaves = max_batch
            .checked_mul(LEAVES_STRIDE)
            .ok_or_else(|| PyValueError::new_err("max_batch * LEAVES_STRIDE overflow"))?;

        let in_obs =
            unsafe { slice_mut_from_ptr::<f32>(io_ptrs.in_obs_f32, max_obs, "in_obs_f32") }?;
        let in_tok =
            unsafe { slice_mut_from_ptr::<i32>(io_ptrs.in_tok_i32, max_tok, "in_tok_i32") }?;
        let in_eq = unsafe { slice_mut_from_ptr::<i32>(io_ptrs.in_eq_i32, max_eq, "in_eq_i32") }?;
        let in_mask =
            unsafe { slice_mut_from_ptr::<f32>(io_ptrs.in_mask_f32, max_mask, "in_mask_f32") }?;
        let mut in_my_deck: Option<&mut [i32]> = if io_ptrs.in_my_deck_i32 != 0 {
            let max_md = max_batch
                .checked_mul(MY_DECK_SLOTS)
                .ok_or_else(|| PyValueError::new_err("max_batch * MY_DECK_SLOTS overflow"))?;
            Some(unsafe {
                slice_mut_from_ptr::<i32>(io_ptrs.in_my_deck_i32, max_md, "in_my_deck_i32")
            }?)
        } else {
            None
        };
        let out_root =
            unsafe { slice_from_ptr::<f32>(io_ptrs.out_root_f32, max_root, "out_root_f32") }?;
        let out_leaves =
            unsafe { slice_from_ptr::<f32>(io_ptrs.out_leaves_f32, max_leaves, "out_leaves_f32") }?;

        let n_games = 2 * m;
        let n_workers = num_workers.clamp(1, n_games);
        let eff_worker_wm = if worker_wm == 0 {
            (n_workers / 2).max(1)
        } else {
            worker_wm.clamp(1, n_workers)
        };
        let sims_a = sims_per_world;
        let sims_b = sims_per_world_b.unwrap_or(sims_per_world);
        let eff_probe_voi = probe_voi.unwrap_or(BeliefSearchConfig::default().probe_voi);
        let eff_mps_weight = if mps_prior_weight.is_finite() {
            mps_prior_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let search_cfg_a = BeliefSearchConfig {
            num_worlds: num_worlds.clamp(1, 32),
            sims_per_world: sims_a.max(1),
            c_puct,
            max_considered_actions: max_considered_actions.max(2),
            deadline_ms: None,
            blind_opp_deck: true,
            use_opp_oracle_leaf: false,
            disable_def_guard,
            max_lethal_depth: max_lethal_depth.min(9),
            probe_voi: eff_probe_voi,
            mps_prior_weight: eff_mps_weight,
            mps_prior_path: mps_prior_path.clone(),
            ..BeliefSearchConfig::default()
        };
        let search_cfg_b = BeliefSearchConfig {
            num_worlds: num_worlds_b.unwrap_or(num_worlds).clamp(1, 32),
            sims_per_world: sims_b.max(1),
            c_puct,
            max_considered_actions: max_considered_actions.max(2),
            deadline_ms: None,
            blind_opp_deck: true,
            use_opp_oracle_leaf: false,
            disable_def_guard,
            max_lethal_depth: max_lethal_depth.min(9),
            probe_voi: eff_probe_voi,
            mps_prior_weight: eff_mps_weight,
            mps_prior_path,
            ..BeliefSearchConfig::default()
        };
        let game_cfg = GameConfigV2 {
            roll_dice_count,
            ..GameConfigV2::default()
        };

        struct PairCardTelemetry {
            n_unique: usize,
            oids: [u32; 30],
            played: [u32; 30],
            tuned: [u32; 30],
            stuck: [u32; 30],
        }
        impl PairCardTelemetry {
            fn from_deck(cards: &[u32; 30]) -> Self {
                let mut sorted = *cards;
                sorted.sort_unstable();
                let mut oids = [0u32; 30];
                let mut n_unique = 0usize;
                for &cid in &sorted {
                    if n_unique == 0 || oids[n_unique - 1] != cid {
                        oids[n_unique] = cid;
                        n_unique += 1;
                    }
                }
                Self {
                    n_unique,
                    oids,
                    played: [0u32; 30],
                    tuned: [0u32; 30],
                    stuck: [0u32; 30],
                }
            }
            #[inline]
            fn slot_of(&self, oid: u32) -> Option<usize> {
                self.oids[..self.n_unique].binary_search(&oid).ok()
            }
        }

        let t0 = Instant::now();
        let broker = BatchEvalBroker::new_with_watermarks(n_workers, eff_worker_wm, leaf_wm);
        let next_game = AtomicUsize::new(0);
        let game_outcomes: Vec<Mutex<(u8, u16)>> =
            (0..n_games).map(|_| Mutex::new((255u8, 0u16))).collect();
        let pair_telemetry: Vec<Mutex<PairCardTelemetry>> = if collect_telemetry {
            parsed_a
                .iter()
                .map(|(_, da_k)| Mutex::new(PairCardTelemetry::from_deck(da_k)))
                .collect()
        } else {
            Vec::new()
        };
        let reg = &REGISTRY_V2;
        let parsed_a_ref = &parsed_a;
        let parsed_b_ref = &parsed_b;
        let cfg_a_ref = &search_cfg_a;
        let cfg_b_ref = &search_cfg_b;
        let outcomes_ref = &game_outcomes;
        let pair_tel_ref = &pair_telemetry;

        let mut root_eval_calls = 0usize;
        let mut leaf_eval_calls = 0usize;
        let mut root_eval_items = 0usize;
        let mut leaf_eval_items = 0usize;
        let mut callback_err: Option<PyErr> = None;

        let dispatch_roots = |reqs: &[RootReq],
                              cb: &Bound<'py, PyAny>,
                              in_obs: &mut [f32],
                              in_tok: &mut [i32],
                              in_eq: &mut [i32],
                              in_mask: &mut [f32],
                              in_my_deck: &mut Option<&mut [i32]>,
                              out_root: &[f32],
                              calls: &mut usize,
                              items: &mut usize|
         -> Result<(), PyErr> {
            let mut off = 0usize;
            while off < reqs.len() {
                let end = (off + max_batch).min(reqs.len());
                let bsz = end - off;
                for (j, req) in reqs[off..end].iter().enumerate() {
                    in_obs[j * ACTOR_OBS_DIM..(j + 1) * ACTOR_OBS_DIM].copy_from_slice(&*req.obs);
                    in_tok[j * NUM_ENTITY_TOKENS..(j + 1) * NUM_ENTITY_TOKENS]
                        .copy_from_slice(&*req.tok);
                    in_eq[j * CHAR_EQUIP_SLOTS..(j + 1) * CHAR_EQUIP_SLOTS]
                        .copy_from_slice(&*req.eq);
                    in_mask[j * ACTION_SPACE_SIZE..(j + 1) * ACTION_SPACE_SIZE]
                        .copy_from_slice(&*req.mask);
                    if let Some(md_buf) = in_my_deck.as_deref_mut() {
                        let dst = &mut md_buf[j * MY_DECK_SLOTS..(j + 1) * MY_DECK_SLOTS];
                        if let Some(src) = &req.my_deck {
                            dst.copy_from_slice(&**src);
                        } else {
                            dst.fill(0);
                        }
                    }
                }
                cb.call1((bsz,))?;
                *calls += 1;
                *items += bsz;
                for (j, req) in reqs[off..end].iter().enumerate() {
                    let row =
                        out_root[j * ROOT_BELIEF_STRIDE..(j + 1) * ROOT_BELIEF_STRIDE].to_vec();
                    req.resp.deliver(Some(row));
                }
                off = end;
            }
            Ok(())
        };

        let dispatch_leaves = |reqs: &[LeafReq],
                               cb: &Bound<'py, PyAny>,
                               in_obs: &mut [f32],
                               in_tok: &mut [i32],
                               in_eq: &mut [i32],
                               in_mask: &mut [f32],
                               in_my_deck: &mut Option<&mut [i32]>,
                               out_leaves: &[f32],
                               calls: &mut usize,
                               items: &mut usize|
         -> Result<(), PyErr> {
            let mut idx_l = 0usize;
            while idx_l < reqs.len() {
                let mut cur_bsz = 0usize;
                let start_l = idx_l;
                while idx_l < reqs.len() {
                    let req_b = reqs[idx_l].bsz;
                    if req_b > max_batch {
                        return Err(PyRuntimeError::new_err(format!(
                            "single worker leaf batch {req_b} exceeds io_ptrs.max_batch {max_batch}"
                        )));
                    }
                    if cur_bsz > 0 && cur_bsz + req_b > max_batch {
                        break;
                    }
                    let req = &reqs[idx_l];
                    in_obs[cur_bsz * ACTOR_OBS_DIM..(cur_bsz + req_b) * ACTOR_OBS_DIM]
                        .copy_from_slice(&req.obs);
                    in_tok[cur_bsz * NUM_ENTITY_TOKENS..(cur_bsz + req_b) * NUM_ENTITY_TOKENS]
                        .copy_from_slice(&req.tok);
                    in_eq[cur_bsz * CHAR_EQUIP_SLOTS..(cur_bsz + req_b) * CHAR_EQUIP_SLOTS]
                        .copy_from_slice(&req.eq);
                    in_mask[cur_bsz * ACTION_SPACE_SIZE..(cur_bsz + req_b) * ACTION_SPACE_SIZE]
                        .copy_from_slice(&req.mask);
                    if let Some(md_buf) = in_my_deck.as_deref_mut() {
                        let dst =
                            &mut md_buf[cur_bsz * MY_DECK_SLOTS..(cur_bsz + req_b) * MY_DECK_SLOTS];
                        if let Some(src) = &req.my_deck {
                            dst.copy_from_slice(src);
                        } else {
                            dst.fill(0);
                        }
                    }
                    cur_bsz += req_b;
                    idx_l += 1;
                }
                cb.call1((cur_bsz,))?;
                *calls += 1;
                *items += cur_bsz;
                let mut row_off = 0usize;
                for req in &reqs[start_l..idx_l] {
                    let len_out = req.bsz * LEAVES_STRIDE;
                    let slice = out_leaves[row_off..row_off + len_out].to_vec();
                    req.resp.deliver(Some(slice));
                    row_off += len_out;
                }
            }
            Ok(())
        };

        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                let broker_ref = &broker;
                let next_ref = &next_game;
                scope.spawn(move || {
                    let _guard = WorkerGuard { broker: broker_ref };
                    let eval_a = QueuedModelEvaluator {
                        broker: broker_ref,
                        model_id: 0,
                    };
                    let eval_b = QueuedModelEvaluator {
                        broker: broker_ref,
                        model_id: if dual_model { 1 } else { 0 },
                    };
                    while !broker_ref.is_aborted() {
                        let g = next_ref.fetch_add(1, Ordering::Relaxed);
                        if g >= n_games {
                            break;
                        }
                        let pair_k = g / 2;
                        let a_seat = (g & 1) as u8;
                        let seed_idx = if crn_group_size > 0 {
                            pair_k % crn_group_size
                        } else {
                            pair_k
                        };
                        let pair_seed = seed
                            .wrapping_mul(1_664_525)
                            .wrapping_add((seed_idx as u32).wrapping_mul(1_013_904_223))
                            .wrapping_add(17)
                            .max(1);
                        let (da_c, da_k) = parsed_a_ref[pair_k];
                        let (db_c, db_k) = parsed_b_ref[pair_k];
                        let mut local_tel = if collect_telemetry {
                            Some(PairCardTelemetry::from_deck(&da_k))
                        } else {
                            None
                        };
                        let (c0, k0, c1, k1) = if a_seat == 0 {
                            (da_c, da_k, db_c, db_k)
                        } else {
                            (db_c, db_k, da_c, da_k)
                        };
                        let mut game =
                            match GameV2::new_game(reg, c0, &k0, c1, &k1, game_cfg, pair_seed) {
                                Ok(gv) => gv,
                                Err(_) => {
                                    let mut slot =
                                        outcomes_ref[g].lock().unwrap_or_else(|e| e.into_inner());
                                    *slot = (255u8, 0u16);
                                    continue;
                                }
                            };
                        let record_tel =
                            |gv: &GameV2, act: Action, tel: &mut Option<PairCardTelemetry>| {
                                let Some(t) = tel.as_mut() else {
                                    return;
                                };
                                if gv.state.current_actor() != Some(a_seat) {
                                    return;
                                }
                                let p = &gv.state.players[a_seat as usize];
                                match act {
                                    Action::PlayCard { hand_idx, .. } => {
                                        if let Some(hc) =
                                            p.hands.as_slice().get(usize::from(hand_idx))
                                            && !hc.not_initial
                                        {
                                            let oid =
                                                reg.entities[usize::from(hc.def_idx)].official_id;
                                            if let Some(s) = t.slot_of(oid) {
                                                t.played[s] = t.played[s].saturating_add(1);
                                            }
                                        }
                                    }
                                    Action::ElementalTuning { hand_idx, .. } => {
                                        if let Some(hc) =
                                            p.hands.as_slice().get(usize::from(hand_idx))
                                            && !hc.not_initial
                                        {
                                            let oid =
                                                reg.entities[usize::from(hc.def_idx)].official_id;
                                            if let Some(s) = t.slot_of(oid) {
                                                t.tuned[s] = t.tuned[s].saturating_add(1);
                                            }
                                        }
                                    }
                                    Action::DeclareEnd => {
                                        for hc in p.hands.as_slice() {
                                            if hc.not_initial {
                                                continue;
                                            }
                                            let oid =
                                                reg.entities[usize::from(hc.def_idx)].official_id;
                                            if let Some(s) = t.slot_of(oid) {
                                                t.stuck[s] = t.stuck[s].saturating_add(1);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            };
                        let mut legal_bits = advance_forced_states_with_hook(&mut game, |gv, a| {
                            record_tel(gv, a, &mut local_tel);
                        });
                        let mut cache_a = MatchEvalCache::with_capacity(256);
                        let mut cache_b = MatchEvalCache::with_capacity(256);
                        let mut step_counter = 0u32;

                        while !broker_ref.is_aborted()
                            && !game.state.is_terminal()
                            && legal_bits != 0
                            && step_counter < 1200
                        {
                            let actor = game.state.current_actor().unwrap_or(0) & 1;
                            let sseed = pair_seed
                                .wrapping_add(step_counter.wrapping_mul(1_000_003))
                                .max(1);
                            let (act_idx, act_sub) = if actor == a_seat {
                                if sims_a == 0 {
                                    choose_greedy_root_action(reg, &game, &eval_a, legal_bits)
                                } else {
                                    let dec = belief_puct_search_blind_detailed_with_eval_cache(
                                        reg,
                                        &game,
                                        &eval_a,
                                        cfg_a_ref.clone(),
                                        sseed,
                                        None,
                                        Some(legal_bits),
                                        None,
                                        Some(&mut cache_a),
                                    );
                                    if dec.action_idx < ACTION_SPACE_SIZE
                                        && ((legal_bits >> dec.action_idx) & 1) != 0
                                    {
                                        (dec.action_idx, dec.sub_target)
                                    } else {
                                        (legal_bits.trailing_zeros() as usize, 0)
                                    }
                                }
                            } else if sims_b == 0 {
                                choose_greedy_root_action(reg, &game, &eval_b, legal_bits)
                            } else {
                                let dec = belief_puct_search_blind_detailed_with_eval_cache(
                                    reg,
                                    &game,
                                    &eval_b,
                                    cfg_b_ref.clone(),
                                    sseed,
                                    None,
                                    Some(legal_bits),
                                    None,
                                    Some(&mut cache_b),
                                );
                                if dec.action_idx < ACTION_SPACE_SIZE
                                    && ((legal_bits >> dec.action_idx) & 1) != 0
                                {
                                    (dec.action_idx, dec.sub_target)
                                } else {
                                    (legal_bits.trailing_zeros() as usize, 0)
                                }
                            };
                            if broker_ref.is_aborted() {
                                break;
                            }
                            if let Some(act) =
                                Action::from_index(act_idx, game.state.waiting.is_choose_active())
                            {
                                record_tel(&game, act, &mut local_tel);
                                game.step_rl_sub(reg, act, act_sub);
                            }
                            step_counter = step_counter.saturating_add(1);
                            legal_bits = advance_forced_states_with_hook(&mut game, |gv, a| {
                                record_tel(gv, a, &mut local_tel);
                            });
                        }

                        if !broker_ref.is_aborted() {
                            if let Some(lt) = local_tel {
                                let mut dst = pair_tel_ref[pair_k]
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                for s in 0..lt.n_unique {
                                    dst.played[s] = dst.played[s].saturating_add(lt.played[s]);
                                    dst.tuned[s] = dst.tuned[s].saturating_add(lt.tuned[s]);
                                    dst.stuck[s] = dst.stuck[s].saturating_add(lt.stuck[s]);
                                }
                            }
                            let w_ab = if game.state.is_terminal() {
                                let w = game.state.winner;
                                if w == a_seat {
                                    0u8
                                } else if w == (a_seat ^ 1) {
                                    1u8
                                } else {
                                    255u8
                                }
                            } else {
                                255u8
                            };
                            let mut slot =
                                outcomes_ref[g].lock().unwrap_or_else(|e| e.into_inner());
                            *slot = (w_ab, game.state.round);
                        }
                    }
                });
            }

            let mut abort_guard = AbortOnDrop {
                broker: &broker,
                armed: true,
            };
            loop {
                let (done, roots, leaves, anchors) =
                    py.detach(|| broker.wait_and_drain_watermark(coalesce_us));
                for a in &anchors {
                    a.resp.deliver(None);
                }
                if done && roots.is_empty() && leaves.is_empty() {
                    break;
                }
                let (mut roots_a, mut roots_b) = (Vec::new(), Vec::new());
                for r in roots {
                    if r.model_id == 1 {
                        roots_b.push(r);
                    } else {
                        roots_a.push(r);
                    }
                }
                let (mut leaves_a, mut leaves_b) = (Vec::new(), Vec::new());
                for l in leaves {
                    if l.model_id == 1 {
                        leaves_b.push(l);
                    } else {
                        leaves_a.push(l);
                    }
                }

                let mut step_err: Option<PyErr> = None;
                if !roots_a.is_empty()
                    && let Err(e) = dispatch_roots(
                        &roots_a,
                        eval_root_fn,
                        in_obs,
                        in_tok,
                        in_eq,
                        in_mask,
                        &mut in_my_deck,
                        out_root,
                        &mut root_eval_calls,
                        &mut root_eval_items,
                    )
                {
                    step_err = Some(e);
                }
                if step_err.is_none()
                    && !roots_b.is_empty()
                    && let Some(cb_b) = eval_root_b_fn
                    && let Err(e) = dispatch_roots(
                        &roots_b,
                        cb_b,
                        in_obs,
                        in_tok,
                        in_eq,
                        in_mask,
                        &mut in_my_deck,
                        out_root,
                        &mut root_eval_calls,
                        &mut root_eval_items,
                    )
                {
                    step_err = Some(e);
                }
                if step_err.is_none()
                    && !leaves_a.is_empty()
                    && let Err(e) = dispatch_leaves(
                        &leaves_a,
                        eval_leaves_fn,
                        in_obs,
                        in_tok,
                        in_eq,
                        in_mask,
                        &mut in_my_deck,
                        out_leaves,
                        &mut leaf_eval_calls,
                        &mut leaf_eval_items,
                    )
                {
                    step_err = Some(e);
                }
                if step_err.is_none()
                    && !leaves_b.is_empty()
                    && let Some(cb_b) = eval_leaves_b_fn
                    && let Err(e) = dispatch_leaves(
                        &leaves_b,
                        cb_b,
                        in_obs,
                        in_tok,
                        in_eq,
                        in_mask,
                        &mut in_my_deck,
                        out_leaves,
                        &mut leaf_eval_calls,
                        &mut leaf_eval_items,
                    )
                {
                    step_err = Some(e);
                }
                if let Some(e) = step_err {
                    callback_err = Some(e);
                    for r in roots_a.drain(..) {
                        r.resp.deliver(None);
                    }
                    for r in roots_b.drain(..) {
                        r.resp.deliver(None);
                    }
                    for l in leaves_a.drain(..) {
                        l.resp.deliver(None);
                    }
                    for l in leaves_b.drain(..) {
                        l.resp.deliver(None);
                    }
                    broker.abort_all();
                    break;
                }
            }
            abort_guard.armed = false;
        });

        if let Some(err) = callback_err {
            return Err(err);
        }

        let mut pair_scores_a = vec![0.0f32; m];
        let mut game_winners = vec![255u8; n_games];
        let mut game_rounds = vec![0u16; n_games];
        let mut a_wins = 0usize;
        let mut b_wins = 0usize;
        let mut draws = 0usize;
        let mut a_s0_wins = 0usize;
        let mut a_s1_wins = 0usize;
        let mut rounds_sum = 0usize;

        for (g, cell) in game_outcomes.iter().enumerate() {
            let (w_ab, r) = *cell.lock().unwrap_or_else(|e| e.into_inner());
            game_winners[g] = w_ab;
            game_rounds[g] = r;
            rounds_sum += r as usize;
            let k = g / 2;
            let a_seat = (g & 1) as u8;
            match w_ab {
                0 => {
                    pair_scores_a[k] += 0.5;
                    a_wins += 1;
                    if a_seat == 0 {
                        a_s0_wins += 1;
                    } else {
                        a_s1_wins += 1;
                    }
                }
                1 => {
                    b_wins += 1;
                }
                _ => {
                    pair_scores_a[k] += 0.25;
                    draws += 1;
                }
            }
        }

        let d = PyDict::new(py);
        d.set_item("pair_scores_a", pair_scores_a)?;
        d.set_item("game_winners", game_winners)?;
        d.set_item("game_rounds", game_rounds)?;
        d.set_item("a_wins", a_wins)?;
        d.set_item("b_wins", b_wins)?;
        d.set_item("draws", draws)?;
        d.set_item("a_s0_wins", a_s0_wins)?;
        d.set_item("a_s1_wins", a_s1_wins)?;
        d.set_item("mean_round", rounds_sum as f64 / n_games as f64)?;
        d.set_item("root_eval_calls", root_eval_calls)?;
        d.set_item("leaf_eval_calls", leaf_eval_calls)?;
        d.set_item("root_eval_items", root_eval_items)?;
        d.set_item("leaf_eval_items", leaf_eval_items)?;
        d.set_item("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0)?;
        if collect_telemetry {
            let py_tel = pyo3::types::PyList::empty(py);
            for cell in &pair_telemetry {
                let t = cell.lock().unwrap_or_else(|e| e.into_inner());
                let entry = PyDict::new(py);
                for s in 0..t.n_unique {
                    entry.set_item(t.oids[s], [t.played[s], t.tuned[s], t.stuck[s]])?;
                }
                py_tel.append(entry)?;
            }
            d.set_item("pair_card_telemetry", py_tel)?;
        }
        Ok(d)
    }
}
