// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Backend-agnostic neural evaluator trait consumed by SO-ISMCTS search and live bot policies.
// Shared across Burn (`retaim-ai`), PyTorch CUDA (`retaim-py`), and native Metal backends.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::PRIVILEGED_DIM;

/// RAII guard decrementing an evaluator's live `in_match_rooms` counter on drop.
pub struct InMatchRoomGuard {
    counter: Arc<AtomicUsize>,
}

impl InMatchRoomGuard {
    #[inline]
    pub fn acquire(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for InMatchRoomGuard {
    #[inline]
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Stride of each row returned by [`SearchEvaluator::eval_root_with_belief`].
pub const ROOT_BELIEF_STRIDE: usize = ACTION_SPACE_SIZE + 1 + PRIVILEGED_DIM;
/// Stride of each row returned by [`SearchEvaluator::eval_leaves`].
pub const LEAVES_STRIDE: usize = ACTION_SPACE_SIZE + 1;
/// Stride of each row returned by [`SearchEvaluator::eval_leaves_with_oracle`].
pub const LEAVES_ORACLE_STRIDE: usize = ACTION_SPACE_SIZE + 2;

/// Smallest pre-warmed GPU batch bucket >= `bsz` (matches `[1, 8, 16, 24, 32, 48, 64, 96, 128]`).
#[inline]
pub const fn eval_batch_bucket_gpu(bsz: usize) -> usize {
    if bsz <= 1 {
        1
    } else if bsz <= 8 {
        8
    } else if bsz <= 16 {
        16
    } else if bsz <= 24 {
        24
    } else if bsz <= 32 {
        32
    } else if bsz <= 48 {
        48
    } else if bsz <= 64 {
        64
    } else if bsz <= 96 {
        96
    } else if bsz <= 128 {
        128
    } else {
        bsz
    }
}

/// Abstract neural evaluator consumed by SO-ISMCTS search and live bot fallback policy.
///
/// Deliberately does *not* require `Send + Sync` so direct `(&RetaimNet, &Device)` references
/// continue to work on backends where `Device` or `RetaimNet` is not `Sync`, while centralized
/// inference clients can implement `Clone + Send + Sync` for multi-room concurrent serving.
pub trait SearchEvaluator {
    /// Active observation/belief encoder schema version (`9` for legacy/v9, `10` for v10).
    #[inline]
    fn schema_version(&self) -> u32 {
        9
    }

    /// Whether the backend pads leaf batches to GPU buckets (e.g. Metal/CUDA/WGPU).
    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        false
    }

    /// Number of concurrently active in-match rooms sharing this evaluator (`>= 1`).
    /// Used for Probe-Then-Commit VOI `1/sqrt(rooms)` budget scaling (never uses slot caps).
    #[inline]
    fn active_rooms(&self) -> usize {
        1
    }

    /// Acquire an RAII guard marking one live room as `in_match` for VOI concurrency scaling.
    #[inline]
    fn enter_match_room(&self) -> Option<InMatchRoomGuard> {
        None
    }

    /// Acquire an RAII guard marking one live room as actively searching (for VOI `1/sqrt(rooms)`
    /// scaling and Metal micro-coalescing without counting idle opponent-turn rooms).
    #[inline]
    fn enter_search_scope(&self) -> Option<InMatchRoomGuard> {
        None
    }

    /// Whether the backend benefits from larger GPU leaf waves (`max_reps = 2/4/8` and
    /// cache-thinned wave refill after cold-tree warmup), even when batches are unpadded
    /// (e.g. Native Apple Silicon Metal).
    #[inline]
    fn prefers_large_gpu_waves(&self) -> bool {
        self.uses_gpu_buckets()
    }

    /// Preferred padded batch bucket size for leaf evaluations (defaults to unpadded `bsz.max(1)`).
    /// GPU backends override this with [`eval_batch_bucket_gpu`] to stay on pre-warmed shapes.
    #[inline]
    fn batch_bucket(&self, bsz: usize) -> usize {
        if self.uses_gpu_buckets() {
            eval_batch_bucket_gpu(bsz)
        } else {
            bsz.max(1)
        }
    }

    /// Evaluate a single root state returning `ACTION_SPACE_SIZE + 1 + PRIVILEGED_DIM` floats:
    /// `[log_probs (122), v_pub (1), belief (64)]`.
    fn eval_root_with_belief(&self, obs: &[f32], tok: &[i32], eq: &[i32], mask: &[f32])
    -> Vec<f32>;

    /// Evaluate `bsz` unpadded leaf states, returning `bsz * (ACTION_SPACE_SIZE + 1)` floats:
    /// per row `[log_probs (122), v_pub (1)]`.
    fn eval_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32>;

    /// Evaluate `bsz` unpadded leaf states with privileged oracle features, returning
    /// `bsz * (ACTION_SPACE_SIZE + 2)` floats: per row `[log_probs (122), p_win (1), o_win (1)]`.
    fn eval_leaves_with_oracle(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32>;

    /// Evaluate a single state for policy fallback, returning `(log_probs[122], v_pub)`.
    fn eval_policy_and_value(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
    ) -> (Vec<f32>, f32) {
        let row = self.eval_leaves(obs, tok, eq, mask, 1);
        let value = row[ACTION_SPACE_SIZE];
        let mut log_probs = row;
        log_probs.truncate(ACTION_SPACE_SIZE);
        (log_probs, value)
    }

    /// Evaluate a single root state with optional sorted starting deck IDs (`my_deck[30]`, `v9`).
    #[inline]
    fn eval_root_with_belief_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        _my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> Vec<f32> {
        self.eval_root_with_belief(obs, tok, eq, mask)
    }

    /// Evaluate `bsz` unpadded leaf states with optional `my_deck[bsz * 30]` (`v9`).
    #[inline]
    fn eval_leaves_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        _my_deck: Option<&[i32]>,
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        self.eval_leaves(obs, tok, eq, mask, bsz)
    }

    /// Evaluate `bsz` unpadded leaf states with optional `my_deck[bsz * 30]` and oracle features (`v9`).
    #[inline]
    fn eval_leaves_with_oracle_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        _my_deck: Option<&[i32]>,
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        self.eval_leaves_with_oracle(obs, tok, eq, priv_v, mask, bsz)
    }

    /// Evaluate a single state for policy fallback with optional `my_deck[30]` (`v9`).
    #[inline]
    fn eval_policy_and_value_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> (Vec<f32>, f32) {
        let row = self.eval_leaves_deck(obs, tok, eq, my_deck, mask, 1);
        let value = row[ACTION_SPACE_SIZE];
        let mut log_probs = row;
        log_probs.truncate(ACTION_SPACE_SIZE);
        (log_probs, value)
    }

    /// Whether a distilled low-latency `FastLeaf` evaluator is attached for `d >= 2` leaf routing.
    #[inline]
    fn has_fast_leaf(&self) -> bool {
        false
    }

    /// Evaluate `bsz` unpadded `d >= 2` leaf states on the optional `FastLeaf` model.
    /// Defaults to [`SearchEvaluator::eval_leaves_deck`] when no fast leaf is attached.
    #[inline]
    fn eval_fast_leaves_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        self.eval_leaves_deck(obs, tok, eq, my_deck, mask, bsz)
    }
}
