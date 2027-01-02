// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Centralized single-device GPU/CPU inference server with cross-room micro-batch
// coalescing for multi-room KOTH serving (`retaim-ai koth`).
//
// Design notes:
// - Initializes `Device` and `RetaimNet` strictly *inside* the dedicated worker thread
//   so backend handles that are `!Send` (e.g. Metal/wgpu) never cross thread boundaries.
// - Pre-warms `[1, 8, 16, 24, 32, 48, 64, 96, 128]` on startup and after every hot-reload so
//   CubeCL/GPU kernel compilation never stalls live RPC timers.
// - Coalesces concurrent `Leaves` requests across rooms up to `MAX_COALESCE_BATCH = 128`
//   and pads once to the smallest bucket in `WARMUP_BUCKETS`, returning only each
//   caller's real unpadded rows.
// - `reload_checkpoint` is fail-closed: any load/metadata error preserves the live model.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "burn-infer")]
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

#[cfg(feature = "burn-infer")]
use burn::prelude::*;
#[cfg(feature = "burn-infer")]
use burn::tensor::FloatDType;
use retaim_core::action::ACTION_SPACE_SIZE;
#[cfg(any(test, feature = "burn-infer"))]
use retaim_core::encoder::PRIVILEGED_DIM;
use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, MY_DECK_SLOTS, NUM_ENTITY_TOKENS};

#[cfg(feature = "burn-infer")]
use crate::checkpoint::{ckpt_stem, load_checkpoint_for_inference, parse_precision_dtype};
#[cfg(feature = "burn-infer")]
use crate::model::{RetaimNet, RetaimNetConfig};
#[cfg(feature = "burn-infer")]
use crate::model_v7::{BurnSearchModel, LoadedModel, RetaimNetV7Config};
#[cfg(feature = "burn-infer")]
use crate::model_v9::RetaimNetV9Config;

/// Pre-warmed batch buckets used for GPU kernel compilation and padded leaf inference.
#[cfg(feature = "burn-infer")]
pub const WARMUP_BUCKETS: [usize; 9] = [1, 8, 16, 24, 32, 48, 64, 96, 128];
/// Maximum combined batch size for cross-room `Leaves` coalescing.
pub const MAX_COALESCE_BATCH: usize = 128;

use retaim_infer_metal::MetalBatchEvaluator;
#[cfg(feature = "burn-infer")]
pub use retaim_search::evaluator::LEAVES_ORACLE_STRIDE;
#[cfg(all(test, feature = "burn-infer"))]
pub use retaim_search::evaluator::ROOT_BELIEF_STRIDE;
pub use retaim_search::evaluator::{LEAVES_STRIDE, SearchEvaluator};

/// Direct single-device Burn evaluator wrapping `(&M, &Device)` for `RetaimNet`, `RetaimNetV7`,
/// or [`LoadedModel`].
#[cfg(feature = "burn-infer")]
#[derive(Clone, Copy)]
pub struct DirectEvaluator<'a, M: BurnSearchModel + ?Sized = RetaimNet>(pub &'a M, pub &'a Device);

/// Direct two-tier Burn evaluator routing root + `d == 1` to flagship `self.0` and `d >= 2` to `self.1`.
#[cfg(feature = "burn-infer")]
#[derive(Clone, Copy)]
pub struct TwoTierDirectEvaluator<'a, M1: BurnSearchModel + ?Sized, M2: BurnSearchModel + ?Sized>(
    pub &'a M1,
    pub &'a M2,
    pub &'a Device,
);

#[cfg(feature = "burn-infer")]
impl<M1: BurnSearchModel + ?Sized, M2: BurnSearchModel + ?Sized> SearchEvaluator
    for TwoTierDirectEvaluator<'_, M1, M2>
{
    #[inline]
    fn schema_version(&self) -> u32 {
        self.0.schema_version()
    }

    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        cfg!(any(feature = "metal", feature = "cuda", feature = "wgpu"))
    }

    #[inline]
    fn batch_bucket(&self, bsz: usize) -> usize {
        eval_batch_bucket(bsz)
    }

    fn eval_root_with_belief(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
    ) -> Vec<f32> {
        run_root_with_belief(self.0, self.2, obs, tok, eq, None, mask)
    }

    fn eval_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves(self.0, self.2, obs, tok, eq, None, mask, bsz)
    }

    fn eval_leaves_with_oracle(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves_with_oracle(self.0, self.2, obs, tok, eq, None, priv_v, mask, bsz)
    }

    fn eval_root_with_belief_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> Vec<f32> {
        run_root_with_belief(self.0, self.2, obs, tok, eq, my_deck, mask)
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
        run_leaves(self.0, self.2, obs, tok, eq, my_deck, mask, bsz)
    }

    fn eval_leaves_with_oracle_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves_with_oracle(self.0, self.2, obs, tok, eq, my_deck, priv_v, mask, bsz)
    }

    #[inline]
    fn has_fast_leaf(&self) -> bool {
        true
    }

    fn eval_fast_leaves_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves(self.1, self.2, obs, tok, eq, my_deck, mask, bsz)
    }
}

/// Smallest pre-warmed bucket >= `bsz` (on GPU backends); unpadded `bsz` on CPU backends.
#[cfg(feature = "burn-infer")]
#[inline]
pub const fn eval_batch_bucket(bsz: usize) -> usize {
    if cfg!(any(feature = "metal", feature = "cuda", feature = "wgpu")) {
        retaim_search::evaluator::eval_batch_bucket_gpu(bsz)
    } else if bsz == 0 {
        1
    } else {
        bsz
    }
}

/// Pre-warm all inference batch buckets so lazy GPU/CubeCL kernels compile before RPC #1.
#[cfg(all(test, feature = "burn-infer"))]
pub(crate) fn warmup_net<M: BurnSearchModel + ?Sized>(net: &M, device: &Device) {
    warmup_net_opts(net, device, false);
}

/// Pre-warm inference batch buckets for belief-root, leaf, and optionally oracle-leaf paths.
#[cfg(feature = "burn-infer")]
pub(crate) fn warmup_net_opts<M: BurnSearchModel + ?Sized>(
    net: &M,
    device: &Device,
    warm_oracle: bool,
) {
    let t0 = Instant::now();
    for bsz in WARMUP_BUCKETS {
        let obs = Tensor::<2>::zeros([bsz, ACTOR_OBS_DIM], device);
        let tok = Tensor::<2, Int>::zeros([bsz, NUM_ENTITY_TOKENS], device);
        let eq = Tensor::<2, Int>::zeros([bsz, CHAR_EQUIP_SLOTS], device);
        let md = Tensor::<2, Int>::zeros([bsz, MY_DECK_SLOTS], device);
        let mask = Tensor::<2>::ones([bsz, ACTION_SPACE_SIZE], device);

        if bsz == 1 {
            let (lp, val, bel) = net.forward_search_with_belief_deck(
                obs.clone(),
                tok.clone(),
                eq.clone(),
                Some(md.clone()),
                mask.clone(),
            );
            let _ = Tensor::cat(vec![lp, val.unsqueeze_dim::<2>(1), bel], 1)
                .slice([0..1, 0..1])
                .into_data();
        }

        let (lp_s, val_s) = if warm_oracle {
            net.forward_search_deck(
                obs.clone(),
                tok.clone(),
                eq.clone(),
                Some(md.clone()),
                mask.clone(),
            )
        } else {
            net.forward_search_deck(obs, tok, eq, Some(md.clone()), mask)
        };
        let _ = Tensor::cat(vec![lp_s, val_s.unsqueeze_dim::<2>(1)], 1)
            .slice([0..1, 0..1])
            .into_data();

        if warm_oracle {
            let obs_o = Tensor::<2>::zeros([bsz, ACTOR_OBS_DIM], device);
            let tok_o = Tensor::<2, Int>::zeros([bsz, NUM_ENTITY_TOKENS], device);
            let eq_o = Tensor::<2, Int>::zeros([bsz, CHAR_EQUIP_SLOTS], device);
            let priv_o = Tensor::<2>::zeros([bsz, net.privileged_dim()], device);
            let mask_o = Tensor::<2>::ones([bsz, ACTION_SPACE_SIZE], device);
            let (lp_o, pwin_o, owin_o) =
                net.forward_search_with_oracle_deck(obs_o, tok_o, eq_o, Some(md), priv_o, mask_o);
            let _ = Tensor::cat(
                vec![
                    lp_o,
                    pwin_o.unsqueeze_dim::<2>(1),
                    owin_o.unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .slice([0..1, 0..1])
            .into_data();
        }
    }
    println!(
        "[RetaimAI] Inference warmup complete (B=1,8,16,24,32,48,64,96,128, oracle={warm_oracle}) in {}ms.",
        t0.elapsed().as_millis()
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

#[cfg(feature = "burn-infer")]
#[inline]
fn run_root_with_belief<M: BurnSearchModel + ?Sized>(
    net: &M,
    device: &Device,
    obs: &[f32],
    tok: &[i32],
    eq: &[i32],
    my_deck: Option<&[i32]>,
    mask: &[f32],
) -> Vec<f32> {
    debug_assert_eq!(obs.len(), ACTOR_OBS_DIM);
    debug_assert_eq!(tok.len(), NUM_ENTITY_TOKENS);
    debug_assert_eq!(eq.len(), CHAR_EQUIP_SLOTS);
    debug_assert_eq!(mask.len(), ACTION_SPACE_SIZE);

    let obs_t = Tensor::<1>::from_data(obs, device).reshape([1, ACTOR_OBS_DIM]);
    let tok_t = Tensor::<1, Int>::from_data(tok, device).reshape([1, NUM_ENTITY_TOKENS]);
    let eq_t = Tensor::<1, Int>::from_data(eq, device).reshape([1, CHAR_EQUIP_SLOTS]);
    let md_t =
        my_deck.map(|md| Tensor::<1, Int>::from_data(md, device).reshape([1, MY_DECK_SLOTS]));
    let msk_t = Tensor::<1>::from_data(mask, device).reshape([1, ACTION_SPACE_SIZE]);
    let (lp_t, val_t, bel_t) = net.forward_search_with_belief_deck(obs_t, tok_t, eq_t, md_t, msk_t);
    // Keep ROOT_BELIEF_STRIDE=187 (`[0..32]` dice/summary + `[32..64]` in_hand buckets),
    // intentionally dropping v10's trailing `in_pile` slice `[64..96]`.
    let bel_64 = if bel_t.dims()[1] > PRIVILEGED_DIM {
        bel_t.slice([0..1, 0..PRIVILEGED_DIM])
    } else {
        bel_t
    };
    let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1), bel_64], 1);
    packed
        .into_data()
        .try_to_vec::<f32>()
        .unwrap_or_else(|e| panic!("inference root readback failed: {e:?}"))
}

#[cfg(feature = "burn-infer")]
fn pad_rows_copy<T: Copy>(src: &[T], bsz: usize, padded_bsz: usize, row_len: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(padded_bsz * row_len);
    out.extend_from_slice(&src[..bsz * row_len]);
    let last_start = (bsz - 1) * row_len;
    for _ in bsz..padded_bsz {
        out.extend_from_within(last_start..last_start + row_len);
    }
    out
}

#[cfg(feature = "burn-infer")]
fn run_leaves<M: BurnSearchModel + ?Sized>(
    net: &M,
    device: &Device,
    obs: &[f32],
    tok: &[i32],
    eq: &[i32],
    my_deck: Option<&[i32]>,
    mask: &[f32],
    bsz: usize,
) -> Vec<f32> {
    if bsz == 0 {
        return Vec::new();
    }
    debug_assert_eq!(obs.len(), bsz * ACTOR_OBS_DIM);
    debug_assert_eq!(tok.len(), bsz * NUM_ENTITY_TOKENS);
    debug_assert_eq!(eq.len(), bsz * CHAR_EQUIP_SLOTS);
    debug_assert_eq!(mask.len(), bsz * ACTION_SPACE_SIZE);

    let padded_bsz = eval_batch_bucket(bsz);
    let (obs_t, tok_t, eq_t, md_t, msk_t) = if padded_bsz > bsz {
        let p_obs = pad_rows_copy(obs, bsz, padded_bsz, ACTOR_OBS_DIM);
        let p_tok = pad_rows_copy(tok, bsz, padded_bsz, NUM_ENTITY_TOKENS);
        let p_eq = pad_rows_copy(eq, bsz, padded_bsz, CHAR_EQUIP_SLOTS);
        let p_msk = pad_rows_copy(mask, bsz, padded_bsz, ACTION_SPACE_SIZE);
        let md_t = my_deck.map(|md| {
            let p_md = pad_rows_copy(md, bsz, padded_bsz, MY_DECK_SLOTS);
            Tensor::<1, Int>::from_data(p_md.as_slice(), device)
                .reshape([padded_bsz, MY_DECK_SLOTS])
        });
        (
            Tensor::<1>::from_data(p_obs.as_slice(), device).reshape([padded_bsz, ACTOR_OBS_DIM]),
            Tensor::<1, Int>::from_data(p_tok.as_slice(), device)
                .reshape([padded_bsz, NUM_ENTITY_TOKENS]),
            Tensor::<1, Int>::from_data(p_eq.as_slice(), device)
                .reshape([padded_bsz, CHAR_EQUIP_SLOTS]),
            md_t,
            Tensor::<1>::from_data(p_msk.as_slice(), device)
                .reshape([padded_bsz, ACTION_SPACE_SIZE]),
        )
    } else {
        let md_t =
            my_deck.map(|md| Tensor::<1, Int>::from_data(md, device).reshape([bsz, MY_DECK_SLOTS]));
        (
            Tensor::<1>::from_data(obs, device).reshape([bsz, ACTOR_OBS_DIM]),
            Tensor::<1, Int>::from_data(tok, device).reshape([bsz, NUM_ENTITY_TOKENS]),
            Tensor::<1, Int>::from_data(eq, device).reshape([bsz, CHAR_EQUIP_SLOTS]),
            md_t,
            Tensor::<1>::from_data(mask, device).reshape([bsz, ACTION_SPACE_SIZE]),
        )
    };
    let (lp_t, val_t) = net.forward_search_deck(obs_t, tok_t, eq_t, md_t, msk_t);
    let packed = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1)], 1);
    let mut out: Vec<f32> = packed
        .into_data()
        .try_to_vec()
        .unwrap_or_else(|e| panic!("inference leaves readback failed: {e:?}"));
    out.truncate(bsz * LEAVES_STRIDE);
    out
}

#[cfg(feature = "burn-infer")]
#[allow(clippy::too_many_arguments)]
fn run_leaves_with_oracle<M: BurnSearchModel + ?Sized>(
    net: &M,
    device: &Device,
    obs: &[f32],
    tok: &[i32],
    eq: &[i32],
    my_deck: Option<&[i32]>,
    priv_v: &[f32],
    mask: &[f32],
    bsz: usize,
) -> Vec<f32> {
    if bsz == 0 {
        return Vec::new();
    }
    debug_assert_eq!(obs.len(), bsz * ACTOR_OBS_DIM);
    debug_assert_eq!(tok.len(), bsz * NUM_ENTITY_TOKENS);
    debug_assert_eq!(eq.len(), bsz * CHAR_EQUIP_SLOTS);
    let priv_dim = net.privileged_dim();
    debug_assert_eq!(priv_v.len(), bsz * priv_dim);
    debug_assert_eq!(mask.len(), bsz * ACTION_SPACE_SIZE);

    let padded_bsz = eval_batch_bucket(bsz);
    let (obs_t, tok_t, eq_t, md_t, priv_t, msk_t) = if padded_bsz > bsz {
        let p_obs = pad_rows_copy(obs, bsz, padded_bsz, ACTOR_OBS_DIM);
        let p_tok = pad_rows_copy(tok, bsz, padded_bsz, NUM_ENTITY_TOKENS);
        let p_eq = pad_rows_copy(eq, bsz, padded_bsz, CHAR_EQUIP_SLOTS);
        let p_priv = pad_rows_copy(priv_v, bsz, padded_bsz, priv_dim);
        let p_msk = pad_rows_copy(mask, bsz, padded_bsz, ACTION_SPACE_SIZE);
        let md_t = my_deck.map(|md| {
            let p_md = pad_rows_copy(md, bsz, padded_bsz, MY_DECK_SLOTS);
            Tensor::<1, Int>::from_data(p_md.as_slice(), device)
                .reshape([padded_bsz, MY_DECK_SLOTS])
        });
        (
            Tensor::<1>::from_data(p_obs.as_slice(), device).reshape([padded_bsz, ACTOR_OBS_DIM]),
            Tensor::<1, Int>::from_data(p_tok.as_slice(), device)
                .reshape([padded_bsz, NUM_ENTITY_TOKENS]),
            Tensor::<1, Int>::from_data(p_eq.as_slice(), device)
                .reshape([padded_bsz, CHAR_EQUIP_SLOTS]),
            md_t,
            Tensor::<1>::from_data(p_priv.as_slice(), device).reshape([padded_bsz, priv_dim]),
            Tensor::<1>::from_data(p_msk.as_slice(), device)
                .reshape([padded_bsz, ACTION_SPACE_SIZE]),
        )
    } else {
        let md_t =
            my_deck.map(|md| Tensor::<1, Int>::from_data(md, device).reshape([bsz, MY_DECK_SLOTS]));
        (
            Tensor::<1>::from_data(obs, device).reshape([bsz, ACTOR_OBS_DIM]),
            Tensor::<1, Int>::from_data(tok, device).reshape([bsz, NUM_ENTITY_TOKENS]),
            Tensor::<1, Int>::from_data(eq, device).reshape([bsz, CHAR_EQUIP_SLOTS]),
            md_t,
            Tensor::<1>::from_data(priv_v, device).reshape([bsz, priv_dim]),
            Tensor::<1>::from_data(mask, device).reshape([bsz, ACTION_SPACE_SIZE]),
        )
    };
    let (lp_t, pwin_t, owin_t) =
        net.forward_search_with_oracle_deck(obs_t, tok_t, eq_t, md_t, priv_t, msk_t);
    let packed = Tensor::cat(
        vec![
            lp_t,
            pwin_t.unsqueeze_dim::<2>(1),
            owin_t.unsqueeze_dim::<2>(1),
        ],
        1,
    );
    let mut out: Vec<f32> = packed
        .into_data()
        .try_to_vec()
        .unwrap_or_else(|e| panic!("inference oracle leaves readback failed: {e:?}"));
    out.truncate(bsz * LEAVES_ORACLE_STRIDE);
    out
}

#[cfg(feature = "burn-infer")]
impl<M: BurnSearchModel + ?Sized> SearchEvaluator for DirectEvaluator<'_, M> {
    #[inline]
    fn schema_version(&self) -> u32 {
        self.0.schema_version()
    }

    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        cfg!(any(feature = "metal", feature = "cuda", feature = "wgpu"))
    }

    #[inline]
    fn prefers_large_gpu_waves(&self) -> bool {
        self.uses_gpu_buckets()
    }

    fn eval_root_with_belief(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
    ) -> Vec<f32> {
        run_root_with_belief(self.0, self.1, obs, tok, eq, None, mask)
    }

    fn eval_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves(self.0, self.1, obs, tok, eq, None, mask, bsz)
    }

    fn eval_leaves_with_oracle(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves_with_oracle(self.0, self.1, obs, tok, eq, None, priv_v, mask, bsz)
    }

    fn eval_root_with_belief_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> Vec<f32> {
        run_root_with_belief(self.0, self.1, obs, tok, eq, my_deck, mask)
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
        run_leaves(self.0, self.1, obs, tok, eq, my_deck, mask, bsz)
    }

    fn eval_leaves_with_oracle_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        run_leaves_with_oracle(self.0, self.1, obs, tok, eq, my_deck, priv_v, mask, bsz)
    }
}

/// Fallible checkpoint loader for fail-closed startup & hot-reload (auto-dispatches `v6` vs `v7`).
/// Never panics on missing files, metadata mismatches, or corrupt legacy checkpoints.
#[cfg(feature = "burn-infer")]
pub(crate) fn try_load_checkpoint_on_device(
    ckpt_path: &str,
    d_model: usize,
    n_heads: usize,
    n_layers: usize,
    use_relu_sq: bool,
    precision: Option<&str>,
    device: &Device,
) -> Result<LoadedModel, String> {
    if d_model == 0 || n_heads == 0 || n_layers == 0 || !d_model.is_multiple_of(n_heads) {
        return Err(format!(
            "invalid model dimensions d_model={d_model} n_heads={n_heads} n_layers={n_layers}"
        ));
    }
    let saved_meta = crate::checkpoint::try_load_meta_net_cfg(ckpt_path)?;
    let (ffn_mult, actor_h3_blocks, critic_h3_blocks) = saved_meta
        .map(|a| (a.ffn_mult, a.actor_h3_blocks, a.critic_h3_blocks))
        .unwrap_or((2, 0, 1));

    let target_dtype = match precision {
        Some(spec) => parse_precision_dtype(spec)?,
        None if cfg!(feature = "cuda") => FloatDType::BF16,
        None if cfg!(any(feature = "metal", feature = "wgpu")) => FloatDType::F16,
        None => FloatDType::F32,
    };

    let st_path = if ckpt_path.ends_with(".safetensors") {
        Some(ckpt_path.to_string())
    } else {
        let candidate = format!("{}.safetensors", ckpt_stem(ckpt_path));
        Path::new(&candidate).exists().then_some(candidate)
    };

    if let Some(v9_meta) = saved_meta.and_then(|a| a.v9) {
        let sp =
            st_path.ok_or_else(|| format!("v9 checkpoint requires .safetensors: {ckpt_path}"))?;
        if !Path::new(&sp).exists() {
            return Err(format!("checkpoint file not found: {sp}"));
        }
        let cfg_v9 = RetaimNetV9Config::new()
            .with_d_model(d_model)
            .with_n_heads(n_heads)
            .with_n_layers(n_layers)
            .with_use_relu_sq(use_relu_sq)
            .with_ffn_mult(ffn_mult)
            .with_actor_h3_blocks(actor_h3_blocks)
            .with_critic_h3_blocks(critic_h3_blocks)
            .with_use_gts_ir_net(v9_meta.use_gts_ir_net)
            .with_use_block_attnres(v9_meta.use_block_attnres)
            .with_attnres_groups(v9_meta.attnres_groups)
            .with_use_full_bus96(v9_meta.use_full_bus96)
            .with_use_r0_deck_compiler(v9_meta.use_r0_deck_compiler)
            .with_use_adt_modes(v9_meta.use_adt_modes)
            .with_use_sheaf_equip(v9_meta.use_sheaf_equip)
            .with_use_simple_deck_pool(v9_meta.use_simple_deck_pool)
            .with_bus_channels(v9_meta.bus_channels)
            .with_r0_d_model(v9_meta.r0_d_model)
            .with_r0_n_heads(v9_meta.r0_n_heads)
            .with_r0_n_layers(v9_meta.r0_n_layers)
            .with_adt_num_modes(v9_meta.adt_num_modes)
            .with_id_soft_cap_radius(v9_meta.id_soft_cap_radius)
            .with_schema_version(v9_meta.schema_version)
            .with_privileged_dim(v9_meta.privileged_dim)
            .with_use_v10_bus_tables(v9_meta.use_v10_bus_tables);
        return cfg_v9
            .init(device)
            .load_safetensors(&sp, target_dtype)
            .map(LoadedModel::v9);
    }

    if let Some(v7_meta) = saved_meta.and_then(|a| a.v7) {
        let sp =
            st_path.ok_or_else(|| format!("v7 checkpoint requires .safetensors: {ckpt_path}"))?;
        if !Path::new(&sp).exists() {
            return Err(format!("checkpoint file not found: {sp}"));
        }
        let cfg_v7 = RetaimNetV7Config::new()
            .with_d_model(d_model)
            .with_n_heads(n_heads)
            .with_n_layers(n_layers)
            .with_use_relu_sq(use_relu_sq)
            .with_ffn_mult(ffn_mult)
            .with_actor_h3_blocks(actor_h3_blocks)
            .with_critic_h3_blocks(critic_h3_blocks)
            .with_use_sheaf_bus(v7_meta.use_sheaf_bus)
            .with_use_r0_hypernet(v7_meta.use_r0_hypernet)
            .with_use_sheaf_sdpa(v7_meta.use_sheaf_sdpa)
            .with_use_mini_evoformer(v7_meta.use_mini_evoformer)
            .with_use_adt_modes(v7_meta.use_adt_modes)
            .with_use_structured_heads(v7_meta.use_structured_heads)
            .with_bus_channels(v7_meta.bus_channels)
            .with_r0_d_model(v7_meta.r0_d_model)
            .with_r0_n_heads(v7_meta.r0_n_heads)
            .with_r0_n_layers(v7_meta.r0_n_layers)
            .with_adt_num_modes(v7_meta.adt_num_modes);
        return cfg_v7
            .init(device)
            .load_safetensors(&sp, target_dtype)
            .map(LoadedModel::v7);
    }

    let cfg = RetaimNetConfig::new()
        .with_d_model(d_model)
        .with_n_heads(n_heads)
        .with_n_layers(n_layers)
        .with_use_relu_sq(use_relu_sq)
        .with_ffn_mult(ffn_mult)
        .with_actor_h3_blocks(actor_h3_blocks)
        .with_critic_h3_blocks(critic_h3_blocks);

    if let Some(sp) = st_path {
        if !Path::new(&sp).exists() {
            return Err(format!("checkpoint file not found: {sp}"));
        }
        return cfg
            .init(device)
            .load_safetensors(&sp, target_dtype)
            .map(LoadedModel::v6);
    }

    if !Path::new(ckpt_path).exists() {
        return Err(format!("checkpoint file not found: {ckpt_path}"));
    }
    let precision_owned = precision.map(str::to_string);
    let ckpt_owned = ckpt_path.to_string();
    catch_unwind(AssertUnwindSafe(|| {
        load_checkpoint_for_inference(&cfg, &ckpt_owned, device, precision_owned.as_deref())
    }))
    .map(LoadedModel::v6)
    .map_err(|_| format!("failed to load legacy checkpoint {ckpt_path}"))
}

struct LeavesReq {
    obs: Vec<f32>,
    tok: Vec<i32>,
    eq: Vec<i32>,
    my_deck: Option<Vec<i32>>,
    mask: Vec<f32>,
    bsz: usize,
    reply: SyncSender<Vec<f32>>,
}

enum EvalMsg {
    RootWithBelief {
        obs: Vec<f32>,
        tok: Vec<i32>,
        eq: Vec<i32>,
        my_deck: Option<Vec<i32>>,
        mask: Vec<f32>,
        reply: SyncSender<Vec<f32>>,
    },
    Leaves(LeavesReq),
    FastLeaves(LeavesReq),
    LeavesWithOracle {
        obs: Vec<f32>,
        tok: Vec<i32>,
        eq: Vec<i32>,
        my_deck: Option<Vec<i32>>,
        priv_v: Vec<f32>,
        mask: Vec<f32>,
        bsz: usize,
        reply: SyncSender<Vec<f32>>,
    },
    #[cfg_attr(not(all(test, feature = "burn-infer")), allow(dead_code))]
    Reload {
        ckpt_path: String,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        use_relu_sq: bool,
        precision: Option<String>,
        reply: SyncSender<Result<(), String>>,
    },
    Shutdown,
}

/// Drop guard on the inference worker thread that guarantees `worker_dead` flips
/// `true` on any abnormal exit (panic or unexpected termination).
struct WorkerDeathGuard {
    worker_dead: Arc<AtomicBool>,
    on_fatal: Option<Arc<dyn Fn() + Send + Sync>>,
    clean_shutdown: bool,
}

impl Drop for WorkerDeathGuard {
    fn drop(&mut self) {
        if !self.clean_shutdown {
            self.worker_dead.store(true, Ordering::SeqCst);
            if thread::panicking() {
                eprintln!(
                    "[RetaimAI] FATAL: inference worker thread panicked; marking worker dead."
                );
            } else {
                eprintln!(
                    "[RetaimAI] FATAL: inference worker thread exited abnormally; marking worker dead."
                );
            }
            let _ = std::io::Write::flush(&mut std::io::stderr());
            if let Some(ref cb) = self.on_fatal {
                cb();
            }
        }
    }
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic")
        .to_string()
}

/// Thread-safe handle to the centralized [`InferenceServer`].
#[derive(Clone)]
pub struct InferenceClient {
    tx: Arc<Mutex<Sender<EvalMsg>>>,
    worker_dead: Arc<AtomicBool>,
    use_gpu_buckets: bool,
    prefer_large_gpu_waves: bool,
    /// Optional cap-based active-room count used to gate micro-coalescing on native Metal.
    active_rooms: Arc<std::sync::atomic::AtomicUsize>,
    /// Live count of concurrently active `in_match` rooms (retained for callers/diagnostics).
    in_match_rooms: Arc<std::sync::atomic::AtomicUsize>,
    /// Live count of rooms currently executing a search call (drives VOI scaling & micro-coalescing).
    searching_rooms: Arc<std::sync::atomic::AtomicUsize>,
    model_arch: String,
    schema_version: u32,
    has_fast_leaf: bool,
}

impl InferenceClient {
    /// Returns `false` if the dedicated GPU/CPU inference worker has exited abnormally.
    pub fn is_alive(&self) -> bool {
        !self.worker_dead.load(Ordering::SeqCst)
    }

    /// Returns the architecture label verified from the loaded in-memory model.
    pub fn model_arch(&self) -> &str {
        &self.model_arch
    }

    /// Update the active-room/worker count used to gate native Metal micro-coalescing.
    pub fn set_active_rooms(&self, count: usize) {
        self.active_rooms.store(count, Ordering::Relaxed);
    }

    fn send_msg(&self, msg: EvalMsg) -> Result<(), &'static str> {
        if !self.is_alive() {
            return Err("inference worker is dead");
        }
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        tx.send(msg)
            .map_err(|_| "inference server channel closed unexpectedly")
    }

    /// Hot-reload a new checkpoint on the worker thread (fail-closed: preserves current model on error).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn reload_checkpoint(
        &self,
        ckpt_path: &str,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        use_relu_sq: bool,
        precision: Option<&str>,
    ) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send_msg(EvalMsg::Reload {
            ckpt_path: ckpt_path.to_string(),
            d_model,
            n_heads,
            n_layers,
            use_relu_sq,
            precision: precision.map(str::to_string),
            reply: reply_tx,
        })
        .map_err(str::to_string)?;
        reply_rx
            .recv()
            .map_err(|_| "inference server stopped during reload".to_string())?
    }
}

impl SearchEvaluator for InferenceClient {
    #[inline]
    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        self.use_gpu_buckets
    }

    #[inline]
    fn prefers_large_gpu_waves(&self) -> bool {
        self.prefer_large_gpu_waves
    }

    #[inline]
    fn active_rooms(&self) -> usize {
        let in_match = self.in_match_rooms.load(Ordering::Relaxed);
        if in_match > 0 {
            self.searching_rooms
                .load(Ordering::Relaxed)
                .min(in_match)
                .max(1)
        } else {
            1
        }
    }

    #[inline]
    fn enter_match_room(&self) -> Option<retaim_search::evaluator::InMatchRoomGuard> {
        Some(retaim_search::evaluator::InMatchRoomGuard::acquire(
            Arc::clone(&self.in_match_rooms),
        ))
    }

    #[inline]
    fn enter_search_scope(&self) -> Option<retaim_search::evaluator::InMatchRoomGuard> {
        Some(retaim_search::evaluator::InMatchRoomGuard::acquire(
            Arc::clone(&self.searching_rooms),
        ))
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

    fn eval_leaves_with_oracle(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        self.eval_leaves_with_oracle_deck(obs, tok, eq, None, priv_v, mask, bsz)
    }

    fn eval_root_with_belief_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
    ) -> Vec<f32> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if let Err(e) = self.send_msg(EvalMsg::RootWithBelief {
            obs: obs.to_vec(),
            tok: tok.to_vec(),
            eq: eq.to_vec(),
            my_deck: my_deck.map(<[i32]>::to_vec),
            mask: mask.to_vec(),
            reply: reply_tx,
        }) {
            panic!("FATAL: inference worker dead during eval_root_with_belief: {e}");
        }
        reply_rx.recv().unwrap_or_else(|_| {
            panic!("FATAL: inference server stopped during eval_root_with_belief")
        })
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
        if bsz == 0 {
            return Vec::new();
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if let Err(e) = self.send_msg(EvalMsg::Leaves(LeavesReq {
            obs: obs.to_vec(),
            tok: tok.to_vec(),
            eq: eq.to_vec(),
            my_deck: my_deck.map(<[i32]>::to_vec),
            mask: mask.to_vec(),
            bsz,
            reply: reply_tx,
        })) {
            panic!("FATAL: inference worker dead during eval_leaves: {e}");
        }
        reply_rx
            .recv()
            .unwrap_or_else(|_| panic!("FATAL: inference server stopped during eval_leaves"))
    }

    fn eval_leaves_with_oracle_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        if bsz == 0 {
            return Vec::new();
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if let Err(e) = self.send_msg(EvalMsg::LeavesWithOracle {
            obs: obs.to_vec(),
            tok: tok.to_vec(),
            eq: eq.to_vec(),
            my_deck: my_deck.map(<[i32]>::to_vec),
            priv_v: priv_v.to_vec(),
            mask: mask.to_vec(),
            bsz,
            reply: reply_tx,
        }) {
            panic!("FATAL: inference worker dead during eval_leaves_with_oracle: {e}");
        }
        reply_rx.recv().unwrap_or_else(|_| {
            panic!("FATAL: inference server stopped during eval_leaves_with_oracle")
        })
    }

    #[inline]
    fn has_fast_leaf(&self) -> bool {
        self.has_fast_leaf
    }

    fn eval_fast_leaves_deck(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        my_deck: Option<&[i32]>,
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        if !self.has_fast_leaf {
            return self.eval_leaves_deck(obs, tok, eq, my_deck, mask, bsz);
        }
        if bsz == 0 {
            return Vec::new();
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if let Err(e) = self.send_msg(EvalMsg::FastLeaves(LeavesReq {
            obs: obs.to_vec(),
            tok: tok.to_vec(),
            eq: eq.to_vec(),
            my_deck: my_deck.map(<[i32]>::to_vec),
            mask: mask.to_vec(),
            bsz,
            reply: reply_tx,
        })) {
            panic!("FATAL: inference worker dead during eval_fast_leaves: {e}");
        }
        reply_rx
            .recv()
            .unwrap_or_else(|_| panic!("FATAL: inference server stopped during eval_fast_leaves"))
    }
}

/// Dedicated single-thread GPU/CPU inference server owning the sole `Device` and [`LoadedModel`].
pub struct InferenceServer {
    tx: Arc<Mutex<Sender<EvalMsg>>>,
    worker: Option<JoinHandle<()>>,
}

impl InferenceServer {
    /// Spawn the inference worker thread. `init_fn` runs strictly *inside* the worker thread
    /// so backend `Device` handles never cross thread boundaries.
    #[cfg(all(test, feature = "burn-infer"))]
    pub fn spawn_with_init<F>(init_fn: F) -> Result<(Self, InferenceClient), String>
    where
        F: FnOnce() -> Result<(Device, LoadedModel), String> + Send + 'static,
    {
        Self::spawn_with_init_opts(false, init_fn)
    }

    /// Spawn the inference worker thread with explicit oracle-leaf warmup control.
    #[cfg(all(test, feature = "burn-infer"))]
    pub fn spawn_with_init_opts<F>(
        warm_oracle: bool,
        init_fn: F,
    ) -> Result<(Self, InferenceClient), String>
    where
        F: FnOnce() -> Result<(Device, LoadedModel), String> + Send + 'static,
    {
        Self::spawn_with_init_opts_and_fatal(warm_oracle, None, init_fn)
    }

    /// Spawn the inference worker thread with oracle-leaf warmup and an abnormal-exit callback.
    #[cfg(all(test, feature = "burn-infer"))]
    pub fn spawn_with_init_opts_and_fatal<F>(
        warm_oracle: bool,
        on_fatal: Option<Arc<dyn Fn() + Send + Sync>>,
        init_fn: F,
    ) -> Result<(Self, InferenceClient), String>
    where
        F: FnOnce() -> Result<(Device, LoadedModel), String> + Send + 'static,
    {
        Self::spawn_with_init_fast_leaf(warm_oracle, on_fatal, move || {
            let (device, net) = init_fn()?;
            Ok((device, net, None))
        })
    }

    /// Spawn the inference worker thread with an optional distilled `FastLeaf` model for `d >= 2`.
    #[cfg(feature = "burn-infer")]
    pub fn spawn_with_init_fast_leaf<F>(
        warm_oracle: bool,
        on_fatal: Option<Arc<dyn Fn() + Send + Sync>>,
        init_fn: F,
    ) -> Result<(Self, InferenceClient), String>
    where
        F: FnOnce() -> Result<(Device, LoadedModel, Option<LoadedModel>), String> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<EvalMsg>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(String, u32, bool), String>>(1);
        let worker_dead = Arc::new(AtomicBool::new(false));
        let worker_dead_thread = Arc::clone(&worker_dead);
        let worker = thread::Builder::new()
            .name("retaim-gpu-infer".to_string())
            .spawn(move || {
                let (device, net, fast_net) = match init_fn() {
                    Ok(triple) => triple,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let mut guard = WorkerDeathGuard {
                    worker_dead: Arc::clone(&worker_dead_thread),
                    on_fatal,
                    clean_shutdown: false,
                };
                warmup_net_opts(&net, &device, warm_oracle);
                if let Some(ref fn_m) = fast_net {
                    warmup_net_opts(fn_m, &device, false);
                }
                let has_fl = fast_net.is_some();
                let _ = ready_tx.send(Ok((
                    net.arch_name().to_string(),
                    net.schema_version(),
                    has_fl,
                )));
                let clean = worker_loop(device, net, fast_net, rx, warm_oracle);
                guard.clean_shutdown = clean;
            })
            .map_err(|e| format!("failed to spawn inference worker thread: {e}"))?;

        let (model_arch, schema_version, has_fast_leaf) = ready_rx
            .recv()
            .map_err(|_| "inference worker exited before reporting ready".to_string())??;

        let shared_tx = Arc::new(Mutex::new(tx));
        let use_gpu = cfg!(any(feature = "metal", feature = "cuda", feature = "wgpu"));
        let client = InferenceClient {
            tx: Arc::clone(&shared_tx),
            worker_dead,
            use_gpu_buckets: use_gpu,
            prefer_large_gpu_waves: use_gpu,
            active_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            in_match_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            searching_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            model_arch,
            schema_version,
            has_fast_leaf,
        };
        Ok((
            Self {
                tx: shared_tx,
                worker: Some(worker),
            },
            client,
        ))
    }

    /// Spawn a native Apple Silicon Metal (`MetalRetaimV6` / `MetalRetaimV7` / `MetalRetaimV9`)
    /// inference worker thread with cross-room `Leaves` coalescing (unpadded `B = 1..=64`)
    /// and an optional distilled `FastLeaf` checkpoint.
    pub fn spawn_native_metal_with_fast_leaf(
        ckpt_path: String,
        fast_leaf_ckpt: Option<String>,
        warm_oracle: bool,
        on_fatal: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<(Self, InferenceClient), String> {
        let (tx, rx) = mpsc::channel::<EvalMsg>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(String, u32, bool), String>>(1);
        let worker_dead = Arc::new(AtomicBool::new(false));
        let worker_dead_thread = Arc::clone(&worker_dead);
        let active_rooms = Arc::new(std::sync::atomic::AtomicUsize::new(1));
        let searching_rooms = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let searching_rooms_thread = Arc::clone(&searching_rooms);
        let worker = thread::Builder::new()
            .name("retaim-native-metal".to_string())
            .spawn(move || {
                let mut eval = match MetalBatchEvaluator::from_file(&ckpt_path) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!(
                            "failed to load native Metal checkpoint {ckpt_path}: {e}"
                        )));
                        return;
                    }
                };
                if let Some(ref fl_path) = fast_leaf_ckpt {
                    eval = match eval.with_fast_leaf_file(fl_path) {
                        Ok(m) => m,
                        Err(e) => {
                            let _ = ready_tx.send(Err(format!(
                                "failed to load native Metal fast-leaf checkpoint {fl_path}: {e}"
                            )));
                            return;
                        }
                    };
                }
                let mut guard = WorkerDeathGuard {
                    worker_dead: Arc::clone(&worker_dead_thread),
                    on_fatal,
                    clean_shutdown: false,
                };
                warmup_native_metal(&eval, warm_oracle);
                let has_fl = eval.has_fast_leaf();
                let meta_m = eval.metadata();
                let _ = ready_tx.send(Ok((meta_m.arch.clone(), meta_m.schema_version(), has_fl)));
                let clean = worker_loop_native_metal(eval, rx, warm_oracle, searching_rooms_thread);
                guard.clean_shutdown = clean;
            })
            .map_err(|e| format!("failed to spawn native Metal inference worker thread: {e}"))?;

        let (model_arch, schema_version, has_fast_leaf) = ready_rx.recv().map_err(|_| {
            "native Metal inference worker exited before reporting ready".to_string()
        })??;

        let shared_tx = Arc::new(Mutex::new(tx));
        let client = InferenceClient {
            tx: Arc::clone(&shared_tx),
            worker_dead,
            use_gpu_buckets: false,
            prefer_large_gpu_waves: true,
            active_rooms,
            in_match_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            searching_rooms,
            model_arch,
            schema_version,
            has_fast_leaf,
        };
        Ok((
            Self {
                tx: shared_tx,
                worker: Some(worker),
            },
            client,
        ))
    }

    /// Gracefully shut down the inference worker thread and wait for it to exit.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        if let Some(handle) = self.worker.take() {
            {
                let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner());
                let _ = tx.send(EvalMsg::Shutdown);
            }
            let _ = handle.join();
        }
    }
}

impl Drop for InferenceServer {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

#[derive(Default)]
struct WorkerStagingBuf {
    obs: Vec<f32>,
    tok: Vec<i32>,
    eq: Vec<i32>,
    my_deck: Vec<i32>,
    mask: Vec<f32>,
}

impl WorkerStagingBuf {
    fn with_capacity() -> Self {
        Self {
            obs: Vec::with_capacity(MAX_COALESCE_BATCH * ACTOR_OBS_DIM),
            tok: Vec::with_capacity(MAX_COALESCE_BATCH * NUM_ENTITY_TOKENS),
            eq: Vec::with_capacity(MAX_COALESCE_BATCH * CHAR_EQUIP_SLOTS),
            my_deck: Vec::with_capacity(MAX_COALESCE_BATCH * MY_DECK_SLOTS),
            mask: Vec::with_capacity(MAX_COALESCE_BATCH * ACTION_SPACE_SIZE),
        }
    }

    fn clear(&mut self) {
        self.obs.clear();
        self.tok.clear();
        self.eq.clear();
        self.my_deck.clear();
        self.mask.clear();
    }
}

#[cfg(feature = "burn-infer")]
fn pad_in_place<T: Copy + Default>(buf: &mut Vec<T>, bsz: usize, padded_bsz: usize, stride: usize) {
    if padded_bsz <= bsz {
        return;
    }
    let extra_rows = padded_bsz - bsz;
    if bsz == 0 || stride == 0 || buf.len() < stride {
        buf.resize(buf.len() + extra_rows * stride, T::default());
        return;
    }
    let last_start = (bsz - 1) * stride;
    let last_end = last_start + stride;
    buf.reserve(extra_rows * stride);
    for _ in 0..extra_rows {
        buf.extend_from_within(last_start..last_end);
    }
}

#[cfg(feature = "burn-infer")]
fn process_leaves_batch<M: BurnSearchModel + ?Sized>(
    net: &M,
    device: &Device,
    first: LeavesReq,
    is_fast: bool,
    rx: &Receiver<EvalMsg>,
    pending: &mut VecDeque<EvalMsg>,
    staging: &mut WorkerStagingBuf,
) {
    let mut group = vec![first];
    let mut combined_bsz = group[0].bsz;

    // Only read ahead from `rx` when no barrier/pending request is already queued.
    // Stopping immediately on the first non-coalescable message preserves strict FIFO ordering
    // across `Reload`, `Shutdown`, `RootWithBelief`, `LeavesWithOracle`, and opposite-tier batches.
    if pending.is_empty() && combined_bsz < MAX_COALESCE_BATCH {
        while let Ok(next) = rx.try_recv() {
            match next {
                EvalMsg::Leaves(req)
                    if !is_fast && combined_bsz + req.bsz <= MAX_COALESCE_BATCH =>
                {
                    combined_bsz += req.bsz;
                    group.push(req);
                    if combined_bsz >= MAX_COALESCE_BATCH {
                        break;
                    }
                }
                EvalMsg::FastLeaves(req)
                    if is_fast && combined_bsz + req.bsz <= MAX_COALESCE_BATCH =>
                {
                    combined_bsz += req.bsz;
                    group.push(req);
                    if combined_bsz >= MAX_COALESCE_BATCH {
                        break;
                    }
                }
                other => {
                    pending.push_back(other);
                    break;
                }
            }
        }
    }

    if group.len() == 1 {
        let Some(req) = group.pop() else {
            return;
        };
        let out = run_leaves(
            net,
            device,
            &req.obs,
            &req.tok,
            &req.eq,
            req.my_deck.as_deref(),
            &req.mask,
            req.bsz,
        );
        let _ = req.reply.send(out);
        return;
    }

    let any_md = group.iter().any(|r| r.my_deck.is_some());
    staging.clear();
    for req in &group {
        staging.obs.extend_from_slice(&req.obs);
        staging.tok.extend_from_slice(&req.tok);
        staging.eq.extend_from_slice(&req.eq);
        if any_md {
            if let Some(ref md) = req.my_deck {
                staging.my_deck.extend_from_slice(md);
            } else {
                staging
                    .my_deck
                    .resize(staging.my_deck.len() + req.bsz * MY_DECK_SLOTS, 0);
            }
        }
        staging.mask.extend_from_slice(&req.mask);
    }
    let padded_bsz = eval_batch_bucket(combined_bsz);
    pad_in_place(&mut staging.obs, combined_bsz, padded_bsz, ACTOR_OBS_DIM);
    pad_in_place(
        &mut staging.tok,
        combined_bsz,
        padded_bsz,
        NUM_ENTITY_TOKENS,
    );
    pad_in_place(&mut staging.eq, combined_bsz, padded_bsz, CHAR_EQUIP_SLOTS);
    if any_md {
        pad_in_place(
            &mut staging.my_deck,
            combined_bsz,
            padded_bsz,
            MY_DECK_SLOTS,
        );
    }
    pad_in_place(
        &mut staging.mask,
        combined_bsz,
        padded_bsz,
        ACTION_SPACE_SIZE,
    );

    let obs_t =
        Tensor::<1>::from_data(staging.obs.as_slice(), device).reshape([padded_bsz, ACTOR_OBS_DIM]);
    let tok_t = Tensor::<1, Int>::from_data(staging.tok.as_slice(), device)
        .reshape([padded_bsz, NUM_ENTITY_TOKENS]);
    let eq_t = Tensor::<1, Int>::from_data(staging.eq.as_slice(), device)
        .reshape([padded_bsz, CHAR_EQUIP_SLOTS]);
    let md_t = any_md.then(|| {
        Tensor::<1, Int>::from_data(staging.my_deck.as_slice(), device)
            .reshape([padded_bsz, MY_DECK_SLOTS])
    });
    let msk_t = Tensor::<1>::from_data(staging.mask.as_slice(), device)
        .reshape([padded_bsz, ACTION_SPACE_SIZE]);
    let (lp_t, val_t) = net.forward_search_deck(obs_t, tok_t, eq_t, md_t, msk_t);
    let packed_t = Tensor::cat(vec![lp_t, val_t.unsqueeze_dim::<2>(1)], 1);
    let mut packed: Vec<f32> = packed_t
        .into_data()
        .try_to_vec()
        .unwrap_or_else(|e| panic!("inference leaves readback failed: {e:?}"));
    packed.truncate(combined_bsz * LEAVES_STRIDE);

    let mut offset = 0usize;
    for req in group {
        let len = req.bsz * LEAVES_STRIDE;
        let slice = packed[offset..offset + len].to_vec();
        offset += len;
        let _ = req.reply.send(slice);
    }
}

#[cfg(feature = "burn-infer")]
fn worker_loop(
    device: Device,
    mut net: LoadedModel,
    fast_net: Option<LoadedModel>,
    rx: Receiver<EvalMsg>,
    warm_oracle: bool,
) -> bool {
    let mut pending: VecDeque<EvalMsg> = VecDeque::new();
    let mut staging = WorkerStagingBuf::with_capacity();
    loop {
        let msg = if let Some(queued) = pending.pop_front() {
            queued
        } else {
            match rx.recv() {
                Ok(m) => m,
                Err(_) => return true,
            }
        };

        match msg {
            EvalMsg::RootWithBelief {
                obs,
                tok,
                eq,
                my_deck,
                mask,
                reply,
            } => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    run_root_with_belief(&net, &device, &obs, &tok, &eq, my_deck.as_deref(), &mask)
                }));
                match res {
                    Ok(out) => {
                        let _ = reply.send(out);
                    }
                    Err(payload) => {
                        eprintln!(
                            "[RetaimAI] FATAL: eval_root_with_belief failed in worker: {}",
                            format_panic_payload(payload)
                        );
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                        return false;
                    }
                }
            }
            EvalMsg::Leaves(req) => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    process_leaves_batch(
                        &net,
                        &device,
                        req,
                        false,
                        &rx,
                        &mut pending,
                        &mut staging,
                    );
                }));
                if let Err(payload) = res {
                    eprintln!(
                        "[RetaimAI] FATAL: eval_leaves failed in worker: {}",
                        format_panic_payload(payload)
                    );
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    return false;
                }
            }
            EvalMsg::FastLeaves(req) => {
                let target_net = fast_net.as_ref().unwrap_or(&net);
                let res = catch_unwind(AssertUnwindSafe(|| {
                    process_leaves_batch(
                        target_net,
                        &device,
                        req,
                        true,
                        &rx,
                        &mut pending,
                        &mut staging,
                    );
                }));
                if let Err(payload) = res {
                    eprintln!(
                        "[RetaimAI] FATAL: eval_fast_leaves failed in worker: {}",
                        format_panic_payload(payload)
                    );
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    return false;
                }
            }
            EvalMsg::LeavesWithOracle {
                obs,
                tok,
                eq,
                my_deck,
                priv_v,
                mask,
                bsz,
                reply,
            } => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    run_leaves_with_oracle(
                        &net,
                        &device,
                        &obs,
                        &tok,
                        &eq,
                        my_deck.as_deref(),
                        &priv_v,
                        &mask,
                        bsz,
                    )
                }));
                match res {
                    Ok(out) => {
                        let _ = reply.send(out);
                    }
                    Err(payload) => {
                        eprintln!(
                            "[RetaimAI] FATAL: eval_leaves_with_oracle failed in worker: {}",
                            format_panic_payload(payload)
                        );
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                        return false;
                    }
                }
            }
            EvalMsg::Reload {
                ckpt_path,
                d_model,
                n_heads,
                n_layers,
                use_relu_sq,
                precision,
                reply,
            } => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    try_load_checkpoint_on_device(
                        &ckpt_path,
                        d_model,
                        n_heads,
                        n_layers,
                        use_relu_sq,
                        precision.as_deref(),
                        &device,
                    )
                }));
                match res {
                    Ok(Ok(new_net)) => {
                        if new_net.schema_version() != net.schema_version() {
                            let _ = reply.send(Err(format!(
                                "cross-schema reload rejected: loaded schema_version={} != active {}",
                                new_net.schema_version(),
                                net.schema_version()
                            )));
                            continue;
                        }
                        let warm_res = catch_unwind(AssertUnwindSafe(|| {
                            warmup_net_opts(&new_net, &device, warm_oracle);
                        }));
                        if let Err(payload) = warm_res {
                            let msg = format_panic_payload(payload);
                            let _ = reply.send(Err(format!("warmup panicked after reload: {msg}")));
                            eprintln!("[RetaimAI] FATAL: warmup panicked during reload: {msg}");
                            let _ = std::io::Write::flush(&mut std::io::stderr());
                            return false;
                        }
                        net = new_net;
                        let _ = reply.send(Ok(()));
                    }
                    Ok(Err(e)) => {
                        let _ = reply.send(Err(e));
                    }
                    Err(payload) => {
                        let msg = format_panic_payload(payload);
                        let _ = reply.send(Err(format!("checkpoint loader panicked: {msg}")));
                    }
                }
            }
            EvalMsg::Shutdown => return true,
        }
    }
}

pub(crate) fn warmup_native_metal(eval: &MetalBatchEvaluator, warm_oracle: bool) {
    let t0 = Instant::now();
    let obs = vec![0.0f32; ACTOR_OBS_DIM];
    let tok = vec![0i32; NUM_ENTITY_TOKENS];
    let eq = vec![0i32; CHAR_EQUIP_SLOTS];
    let mask = vec![1.0f32; ACTION_SPACE_SIZE];
    let _ = eval.eval_root_with_belief(&obs, &tok, &eq, &mask);
    if warm_oracle {
        let priv_v = vec![0.0f32; eval.metadata().privileged_dim()];
        let _ = eval.eval_leaves_with_oracle(&obs, &tok, &eq, &priv_v, &mask, 1);
    }
    if eval.has_fast_leaf() {
        for b in [1usize, 8, 16, 32] {
            let f_obs = vec![0.0f32; b * ACTOR_OBS_DIM];
            let f_tok = vec![0i32; b * NUM_ENTITY_TOKENS];
            let f_eq = vec![0i32; b * CHAR_EQUIP_SLOTS];
            let f_msk = vec![1.0f32; b * ACTION_SPACE_SIZE];
            let _ = eval.eval_fast_leaves_deck(&f_obs, &f_tok, &f_eq, None, &f_msk, b);
        }
    }
    println!(
        "[RetaimAI] Native Metal ({}, arch={}, fast_leaf={}) warmup complete (oracle={warm_oracle}) in {}ms.",
        eval.device_name(),
        eval.metadata().arch,
        eval.has_fast_leaf(),
        t0.elapsed().as_millis()
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

fn process_leaves_batch_native_metal(
    eval: &MetalBatchEvaluator,
    first: LeavesReq,
    is_fast: bool,
    rx: &Receiver<EvalMsg>,
    pending: &mut VecDeque<EvalMsg>,
    staging: &mut WorkerStagingBuf,
    searching_rooms: &std::sync::atomic::AtomicUsize,
) {
    let mut group = vec![first];
    let mut combined_bsz = group[0].bsz;

    if pending.is_empty() && combined_bsz < MAX_COALESCE_BATCH {
        while let Ok(next) = rx.try_recv() {
            match next {
                EvalMsg::Leaves(req)
                    if !is_fast && combined_bsz + req.bsz <= MAX_COALESCE_BATCH =>
                {
                    combined_bsz += req.bsz;
                    group.push(req);
                    if combined_bsz >= MAX_COALESCE_BATCH {
                        break;
                    }
                }
                EvalMsg::FastLeaves(req)
                    if is_fast && combined_bsz + req.bsz <= MAX_COALESCE_BATCH =>
                {
                    combined_bsz += req.bsz;
                    group.push(req);
                    if combined_bsz >= MAX_COALESCE_BATCH {
                        break;
                    }
                }
                other => {
                    pending.push_back(other);
                    break;
                }
            }
        }
        // Bounded 150 µs micro-coalesce window ONLY when >1 room is actively searching and batch < 32.
        // Zero extra latency in single-room / idle-opponent-turn KOTH / 1-worker arena or eval mode.
        let coalesce_target = 32usize;
        if pending.is_empty()
            && searching_rooms.load(Ordering::Relaxed) > 1
            && combined_bsz < coalesce_target
        {
            let deadline = Instant::now() + std::time::Duration::from_micros(150);
            while combined_bsz < coalesce_target {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                match rx.recv_timeout(rem) {
                    Ok(EvalMsg::Leaves(req))
                        if !is_fast && combined_bsz + req.bsz <= MAX_COALESCE_BATCH =>
                    {
                        combined_bsz += req.bsz;
                        group.push(req);
                    }
                    Ok(EvalMsg::FastLeaves(req))
                        if is_fast && combined_bsz + req.bsz <= MAX_COALESCE_BATCH =>
                    {
                        combined_bsz += req.bsz;
                        group.push(req);
                    }
                    Ok(other) => {
                        pending.push_back(other);
                        break;
                    }
                    Err(_) => break,
                }
            }
        }
    }

    if group.len() == 1 {
        let Some(req) = group.pop() else {
            return;
        };
        let out = if is_fast {
            eval.eval_fast_leaves_deck(
                &req.obs,
                &req.tok,
                &req.eq,
                req.my_deck.as_deref(),
                &req.mask,
                req.bsz,
            )
        } else {
            eval.eval_leaves_deck(
                &req.obs,
                &req.tok,
                &req.eq,
                req.my_deck.as_deref(),
                &req.mask,
                req.bsz,
            )
        };
        let _ = req.reply.send(out);
        return;
    }

    let any_md = group.iter().any(|r| r.my_deck.is_some());
    staging.clear();
    for req in &group {
        staging.obs.extend_from_slice(&req.obs);
        staging.tok.extend_from_slice(&req.tok);
        staging.eq.extend_from_slice(&req.eq);
        if any_md {
            if let Some(ref md) = req.my_deck {
                staging.my_deck.extend_from_slice(md);
            } else {
                staging
                    .my_deck
                    .resize(staging.my_deck.len() + req.bsz * MY_DECK_SLOTS, 0);
            }
        }
        staging.mask.extend_from_slice(&req.mask);
    }
    let packed = if is_fast {
        eval.eval_fast_leaves_deck(
            &staging.obs,
            &staging.tok,
            &staging.eq,
            any_md.then_some(staging.my_deck.as_slice()),
            &staging.mask,
            combined_bsz,
        )
    } else {
        eval.eval_leaves_deck(
            &staging.obs,
            &staging.tok,
            &staging.eq,
            any_md.then_some(staging.my_deck.as_slice()),
            &staging.mask,
            combined_bsz,
        )
    };
    let mut offset = 0usize;
    for req in group {
        let len = req.bsz * LEAVES_STRIDE;
        let slice = packed[offset..offset + len].to_vec();
        offset += len;
        let _ = req.reply.send(slice);
    }
}

fn worker_loop_native_metal(
    mut eval: MetalBatchEvaluator,
    rx: Receiver<EvalMsg>,
    warm_oracle: bool,
    searching_rooms: Arc<std::sync::atomic::AtomicUsize>,
) -> bool {
    let mut pending: VecDeque<EvalMsg> = VecDeque::new();
    let mut staging = WorkerStagingBuf::with_capacity();
    loop {
        let msg = if let Some(queued) = pending.pop_front() {
            queued
        } else {
            match rx.recv() {
                Ok(m) => m,
                Err(_) => return true,
            }
        };

        match msg {
            EvalMsg::RootWithBelief {
                obs,
                tok,
                eq,
                my_deck,
                mask,
                reply,
            } => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    eval.eval_root_with_belief_deck(&obs, &tok, &eq, my_deck.as_deref(), &mask)
                }));
                match res {
                    Ok(out) => {
                        let _ = reply.send(out);
                    }
                    Err(payload) => {
                        eprintln!(
                            "[RetaimAI] FATAL: native Metal eval_root_with_belief failed: {}",
                            format_panic_payload(payload)
                        );
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                        return false;
                    }
                }
            }
            EvalMsg::Leaves(req) => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    process_leaves_batch_native_metal(
                        &eval,
                        req,
                        false,
                        &rx,
                        &mut pending,
                        &mut staging,
                        &searching_rooms,
                    );
                }));
                if let Err(payload) = res {
                    eprintln!(
                        "[RetaimAI] FATAL: native Metal eval_leaves failed: {}",
                        format_panic_payload(payload)
                    );
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    return false;
                }
            }
            EvalMsg::FastLeaves(req) => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    process_leaves_batch_native_metal(
                        &eval,
                        req,
                        true,
                        &rx,
                        &mut pending,
                        &mut staging,
                        &searching_rooms,
                    );
                }));
                if let Err(payload) = res {
                    eprintln!(
                        "[RetaimAI] FATAL: native Metal eval_fast_leaves failed: {}",
                        format_panic_payload(payload)
                    );
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    return false;
                }
            }
            EvalMsg::LeavesWithOracle {
                obs,
                tok,
                eq,
                my_deck,
                priv_v,
                mask,
                bsz,
                reply,
            } => {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    eval.eval_leaves_with_oracle_deck(
                        &obs,
                        &tok,
                        &eq,
                        my_deck.as_deref(),
                        &priv_v,
                        &mask,
                        bsz,
                    )
                }));
                match res {
                    Ok(out) => {
                        let _ = reply.send(out);
                    }
                    Err(payload) => {
                        eprintln!(
                            "[RetaimAI] FATAL: native Metal eval_leaves_with_oracle failed: {}",
                            format_panic_payload(payload)
                        );
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                        return false;
                    }
                }
            }
            EvalMsg::Reload {
                ckpt_path, reply, ..
            } => match MetalBatchEvaluator::from_file(&ckpt_path) {
                Ok(new_eval) => {
                    warmup_native_metal(&new_eval, warm_oracle);
                    eval = new_eval;
                    let _ = reply.send(Ok(()));
                }
                Err(e) => {
                    let _ = reply.send(Err(format!(
                        "failed to reload native Metal checkpoint {ckpt_path}: {e}"
                    )));
                }
            },
            EvalMsg::Shutdown => return true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "burn-infer")]
    use std::sync::Barrier;

    fn make_synthetic_inputs(
        bsz: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>) {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((s >> 33) as f32) / (u32::MAX as f32)) * 0.2 - 0.1
        };
        let obs: Vec<f32> = (0..bsz * ACTOR_OBS_DIM).map(|_| next_f()).collect();
        let tok: Vec<i32> = (0..bsz * NUM_ENTITY_TOKENS)
            .map(|i| (i % 64) as i32)
            .collect();
        let eq: Vec<i32> = (0..bsz * CHAR_EQUIP_SLOTS)
            .map(|i| (i % 16) as i32)
            .collect();
        let priv_v: Vec<f32> = (0..bsz * PRIVILEGED_DIM).map(|_| next_f()).collect();
        let mut mask = vec![0.0f32; bsz * ACTION_SPACE_SIZE];
        for r in 0..bsz {
            mask[r * ACTION_SPACE_SIZE] = 1.0;
            mask[r * ACTION_SPACE_SIZE + (r % 5) + 1] = 1.0;
        }
        (obs, tok, eq, priv_v, mask)
    }

    #[cfg(feature = "burn-infer")]
    fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{label} length mismatch");
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(
                g.is_finite() && e.is_finite(),
                "{label}[{i}] non-finite: got={g} exp={e}"
            );
            let diff = (g - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}] mismatch: got={g} exp={e} diff={diff} > tol={tol}"
            );
        }
    }

    #[cfg(feature = "burn-infer")]
    fn spawn_server_from_ref(
        tag: &str,
        ref_net: &RetaimNet,
        cfg: &RetaimNetConfig,
    ) -> (InferenceServer, InferenceClient, std::path::PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("retaim_infer_test_{tag}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let stem = dir.join("model");
        let stem_str = stem.to_string_lossy().to_string();
        crate::checkpoint::save_checkpoint(ref_net, &stem_str);
        let (d_model, n_heads, n_layers, use_relu_sq) =
            (cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.use_relu_sq);
        let (server, client) = InferenceServer::spawn_with_init(move || {
            let d = Device::default();
            let n = try_load_checkpoint_on_device(
                &format!("{stem_str}.bpk"),
                d_model,
                n_heads,
                n_layers,
                use_relu_sq,
                Some("f32"),
                &d,
            )?;
            Ok((d, n))
        })
        .expect("spawn inference server");
        (server, client, dir)
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn inference_client_matches_direct_evaluator_all_paths() {
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);

        let ref_device = Device::default();
        let ref_net = cfg.init(&ref_device);
        let (server, client, tmp_dir) = spawn_server_from_ref("all_paths", &ref_net, &cfg);

        let direct = DirectEvaluator(&ref_net, &ref_device);

        // 1. Root with belief
        let (obs1, tok1, eq1, _, msk1) = make_synthetic_inputs(1, 1);
        let exp_root = direct.eval_root_with_belief(&obs1, &tok1, &eq1, &msk1);
        let got_root = client.eval_root_with_belief(&obs1, &tok1, &eq1, &msk1);
        assert_eq!(got_root.len(), ROOT_BELIEF_STRIDE);
        assert_close("root_with_belief", &got_root, &exp_root, 1e-6);

        // 2. Leaves (bsz = 5)
        let (obs5, tok5, eq5, priv5, msk5) = make_synthetic_inputs(5, 2);
        let exp_leaves = direct.eval_leaves(&obs5, &tok5, &eq5, &msk5, 5);
        let got_leaves = client.eval_leaves(&obs5, &tok5, &eq5, &msk5, 5);
        assert_eq!(got_leaves.len(), 5 * LEAVES_STRIDE);
        assert_close("leaves", &got_leaves, &exp_leaves, 1e-6);

        // 3. Leaves with oracle (bsz = 5)
        let exp_oracle = direct.eval_leaves_with_oracle(&obs5, &tok5, &eq5, &priv5, &msk5, 5);
        let got_oracle = client.eval_leaves_with_oracle(&obs5, &tok5, &eq5, &priv5, &msk5, 5);
        assert_eq!(got_oracle.len(), 5 * LEAVES_ORACLE_STRIDE);
        assert_close("leaves_with_oracle", &got_oracle, &exp_oracle, 1e-6);

        // 4. Policy fallback helper
        let (exp_lp, exp_v) = direct.eval_policy_and_value(&obs1, &tok1, &eq1, &msk1);
        let (got_lp, got_v) = client.eval_policy_and_value(&obs1, &tok1, &eq1, &msk1);
        assert_close("policy_fallback_lp", &got_lp, &exp_lp, 1e-6);
        assert!((got_v - exp_v).abs() <= 1e-6);

        // 5. Fail-closed reload keeps existing model alive
        let err = client.reload_checkpoint(
            "/nonexistent/path/model.safetensors",
            32,
            2,
            1,
            false,
            Some("f32"),
        );
        assert!(err.is_err(), "reload of nonexistent path must fail");
        let after_fail = client.eval_root_with_belief(&obs1, &tok1, &eq1, &msk1);
        assert_close("after_failed_reload", &after_fail, &exp_root, 1e-6);

        server.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn inference_client_concurrent_coalescing_matches_direct() {
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let ref_device = Device::default();
        let ref_net = cfg.init(&ref_device);
        let direct = DirectEvaluator(&ref_net, &ref_device);

        let (server, client, tmp_dir) = spawn_server_from_ref("coalesce", &ref_net, &cfg);

        let n_threads = 8usize;
        let bsz_each = 4usize;
        let mut expected = Vec::with_capacity(n_threads);
        let mut inputs = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let (obs, tok, eq, _, msk) = make_synthetic_inputs(bsz_each, 100 + tid as u64);
            expected.push(direct.eval_leaves(&obs, &tok, &eq, &msk, bsz_each));
            inputs.push((obs, tok, eq, msk));
        }

        let barrier = Arc::new(Barrier::new(n_threads));
        let handles: Vec<_> = inputs
            .into_iter()
            .enumerate()
            .map(|(tid, (obs, tok, eq, msk))| {
                let c = client.clone();
                let b = Arc::clone(&barrier);
                thread::spawn(move || {
                    b.wait();
                    let mut out_all = Vec::with_capacity(3);
                    for _ in 0..3 {
                        out_all.push(c.eval_leaves(&obs, &tok, &eq, &msk, bsz_each));
                    }
                    (tid, out_all)
                })
            })
            .collect();

        for h in handles {
            let (tid, results) = h.join().expect("worker thread panicked");
            for (iter, got) in results.into_iter().enumerate() {
                assert_close(&format!("t{tid}_iter{iter}"), &got, &expected[tid], 1e-6);
            }
        }

        server.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn leaves_batch_respects_pending_reload_barrier() {
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let device = Device::default();
        let net = cfg.init(&device);

        let mk_req = |bsz: usize, seed: u64| {
            let (obs, tok, eq, _, mask) = make_synthetic_inputs(bsz, seed);
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            (
                LeavesReq {
                    obs,
                    tok,
                    eq,
                    my_deck: None,
                    mask,
                    bsz,
                    reply: reply_tx,
                },
                reply_rx,
            )
        };

        // Scenario 1: `pending` already holds [Leaves(30), Reload] while `Leaves(8)` sits on `rx`.
        // Neither `Leaves(40)` nor `Leaves(30)` may pull `Leaves(8)` ahead of `Reload`.
        let (tx, rx) = mpsc::channel::<EvalMsg>();
        let (req40, rx40) = mk_req(40, 11);
        let (req30, rx30) = mk_req(30, 22);
        let (req8, rx8) = mk_req(8, 33);
        let (reload_reply, _reload_rx) = mpsc::sync_channel(1);
        let mut pending = VecDeque::new();
        pending.push_back(EvalMsg::Leaves(req30));
        pending.push_back(EvalMsg::Reload {
            ckpt_path: "/nonexistent.safetensors".to_string(),
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            use_relu_sq: false,
            precision: Some("f32".to_string()),
            reply: reload_reply,
        });
        tx.send(EvalMsg::Leaves(req8)).unwrap();

        let mut staging = WorkerStagingBuf::with_capacity();
        process_leaves_batch(&net, &device, req40, false, &rx, &mut pending, &mut staging);
        assert_eq!(rx40.recv().unwrap().len(), 40 * LEAVES_STRIDE);
        assert!(
            rx8.try_recv().is_err(),
            "Leaves(8) bypassed pending barrier on Leaves(40)"
        );
        assert_eq!(pending.len(), 2);

        let Some(EvalMsg::Leaves(popped30)) = pending.pop_front() else {
            panic!("expected Leaves(30) at front of pending");
        };
        process_leaves_batch(
            &net,
            &device,
            popped30,
            false,
            &rx,
            &mut pending,
            &mut staging,
        );
        assert_eq!(rx30.recv().unwrap().len(), 30 * LEAVES_STRIDE);
        assert!(
            rx8.try_recv().is_err(),
            "Leaves(8) bypassed pending Reload barrier on Leaves(30)"
        );
        assert!(matches!(pending.front(), Some(EvalMsg::Reload { .. })));

        // Scenario 2: empty `pending`, `rx` holds [Leaves(30), Reload, Leaves(8)].
        // `Leaves(MAX_COALESCE_BATCH - 24)` stops at `Leaves(30)` (oversized) and must NOT read ahead past it.
        let (tx2, rx2) = mpsc::channel::<EvalMsg>();
        let bsz_head = MAX_COALESCE_BATCH - 24;
        let (req40_b, rx40_b) = mk_req(bsz_head, 44);
        let (req30_b, _rx30_b) = mk_req(30, 55);
        let (req8_b, rx8_b) = mk_req(8, 66);
        let (reload_reply_b, _reload_rx_b) = mpsc::sync_channel(1);
        let mut pending2 = VecDeque::new();
        tx2.send(EvalMsg::Leaves(req30_b)).unwrap();
        tx2.send(EvalMsg::Reload {
            ckpt_path: "/nonexistent.safetensors".to_string(),
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            use_relu_sq: false,
            precision: Some("f32".to_string()),
            reply: reload_reply_b,
        })
        .unwrap();
        tx2.send(EvalMsg::Leaves(req8_b)).unwrap();

        process_leaves_batch(
            &net,
            &device,
            req40_b,
            false,
            &rx2,
            &mut pending2,
            &mut staging,
        );
        assert_eq!(rx40_b.recv().unwrap().len(), bsz_head * LEAVES_STRIDE);
        assert_eq!(pending2.len(), 1);
        assert!(matches!(pending2.front(), Some(EvalMsg::Leaves(_))));
        assert!(
            rx8_b.try_recv().is_err(),
            "Leaves(8) bypassed Reload barrier from rx"
        );
    }

    #[test]
    fn worker_death_guard_marks_dead_on_abnormal_exit() {
        let dead = Arc::new(AtomicBool::new(false));
        {
            let _g = WorkerDeathGuard {
                worker_dead: Arc::clone(&dead),
                on_fatal: None,
                clean_shutdown: false,
            };
        }
        assert!(dead.load(Ordering::SeqCst));

        let alive = Arc::new(AtomicBool::new(false));
        {
            let mut g = WorkerDeathGuard {
                worker_dead: Arc::clone(&alive),
                on_fatal: None,
                clean_shutdown: false,
            };
            g.clean_shutdown = true;
        }
        assert!(!alive.load(Ordering::SeqCst));
    }

    #[test]
    fn client_reports_dead_when_flag_set() {
        let (tx, _rx) = mpsc::channel::<EvalMsg>();
        let dead = Arc::new(AtomicBool::new(true));
        let client = InferenceClient {
            tx: Arc::new(Mutex::new(tx)),
            worker_dead: dead,
            use_gpu_buckets: false,
            prefer_large_gpu_waves: false,
            active_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            in_match_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            searching_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            model_arch: String::new(),
            schema_version: 9,
            has_fast_leaf: false,
        };
        assert!(!client.is_alive());
        let err = client.reload_checkpoint("x", 32, 2, 1, false, Some("f32"));
        assert!(err.is_err());
        let (obs, tok, eq, _, mask) = make_synthetic_inputs(1, 7);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            client.eval_leaves(&obs, &tok, &eq, &mask, 1);
        }));
        assert!(panicked.is_err());
    }

    #[test]
    fn active_rooms_gates_voi_on_in_match_rooms_for_arena_determinism() {
        let (tx, _rx) = mpsc::channel::<EvalMsg>();
        let client = InferenceClient {
            tx: Arc::new(Mutex::new(tx)),
            worker_dead: Arc::new(AtomicBool::new(false)),
            use_gpu_buckets: false,
            prefer_large_gpu_waves: false,
            active_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(8)),
            in_match_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            searching_rooms: Arc::new(std::sync::atomic::AtomicUsize::new(4)),
            model_arch: String::new(),
            schema_version: 9,
            has_fast_leaf: false,
        };
        // Offline arena (`in_match_rooms == 0`): VOI room count stays 1 regardless of searching threads.
        assert_eq!(client.active_rooms(), 1);
        // Live KOTH/bot (`in_match_rooms == 5`, `searching_rooms == 2`): scales by actively searching rooms.
        client.in_match_rooms.store(5, Ordering::Relaxed);
        client.searching_rooms.store(2, Ordering::Relaxed);
        assert_eq!(client.active_rooms(), 2);
        // Bounded above by `in_match_rooms` if extra transient guards exist.
        client.searching_rooms.store(9, Ordering::Relaxed);
        assert_eq!(client.active_rooms(), 5);
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn fast_leaf_server_routes_distinct_model_and_coalesces() {
        let (srv, cli) = InferenceServer::spawn_with_init_fast_leaf(false, None, || {
            let device = Device::default();
            let flagship_cfg = RetaimNetConfig::new()
                .with_d_model(32)
                .with_n_heads(2)
                .with_n_layers(1);
            let fast_cfg = RetaimNetConfig::new()
                .with_d_model(16)
                .with_n_heads(2)
                .with_n_layers(1);
            let flagship = LoadedModel::v6(flagship_cfg.init(&device));
            let fast = LoadedModel::v6(fast_cfg.init(&device));
            Ok((device, flagship, Some(fast)))
        })
        .expect("spawn fast-leaf server");
        assert!(cli.has_fast_leaf());

        let (obs, tok, eq, _, mask) = make_synthetic_inputs(2, 123);
        let c1 = cli.clone();
        let c2 = cli.clone();
        let (o1, t1, e1, m1) = (obs.clone(), tok.clone(), eq.clone(), mask.clone());
        let (o2, t2, e2, m2) = (obs.clone(), tok.clone(), eq.clone(), mask.clone());
        let h1 = thread::spawn(move || c1.eval_fast_leaves_deck(&o1, &t1, &e1, None, &m1, 2));
        let h2 = thread::spawn(move || c2.eval_fast_leaves_deck(&o2, &t2, &e2, None, &m2, 2));
        let fast_1 = h1.join().unwrap();
        let fast_2 = h2.join().unwrap();
        let flagship_out = cli.eval_leaves_deck(&obs, &tok, &eq, None, &mask, 2);

        assert_eq!(fast_1.len(), 2 * LEAVES_STRIDE);
        assert_eq!(fast_2.len(), 2 * LEAVES_STRIDE);
        for (a, b) in fast_1.iter().zip(fast_2.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(
            fast_1
                .iter()
                .zip(flagship_out.iter())
                .any(|(a, b)| (a - b).abs() > 1e-5),
            "fast_leaf must route to distinct model weights"
        );
        srv.shutdown();
    }
}
