// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v2 Pure-Rust History-Aware Entity-Centric Transformer with:
// - Pre-LN Transformer over [Global CLS] + 32 Board Entities + 8 Action History Tokens
// - Present-Masked Entity Pooling (empty slots never dilute active entities)
// - Asymmetric Oracle Critic + Auxiliary Belief Head
// - Zero-extra-parameter Belief-Conditioned Public Value head (`forward_search`) for Belief-PUCT.

use burn::config::Config;
use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
};
use burn::prelude::*;
use burn::tensor::{DType, FloatDType, activation::log_softmax};
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOKEN_FEAT_DIM};

#[derive(Config, Debug)]
pub struct RetaimNetConfig {
    #[config(default = 4500)]
    pub vocab_size: usize,
    #[config(default = 128)]
    pub d_model: usize,
    #[config(default = 4)]
    pub n_heads: usize,
    #[config(default = 3)]
    pub n_layers: usize,
}

impl RetaimNetConfig {
    pub fn init(&self, device: &Device) -> RetaimNet {
        let d = self.d_model;
        let id_emb = EmbeddingConfig::new(self.vocab_size, 32).init(device);
        let global_fc = LinearConfig::new(GLOBAL_FEAT_DIM, d).init(device);
        let global_ln = LayerNormConfig::new(d).init(device);
        let token_fc = LinearConfig::new(TOKEN_FEAT_DIM + 32, d).init(device);
        let token_ln = LayerNormConfig::new(d).init(device);

        let encoder = TransformerEncoderConfig::new(d, d * 3, self.n_heads, self.n_layers)
            .with_dropout(0.0)
            .with_norm_first(true)
            .init(device);

        // Separate board-entity pooled summary + history pooled summary + global CLS -> 3 * d
        let actor_fc1 = LinearConfig::new(d * 3, d).init(device);
        let actor_ln = LayerNormConfig::new(d).init(device);
        let actor_fc2 = LinearConfig::new(d, ACTION_SPACE_SIZE).init(device);

        let critic_fc1 = LinearConfig::new(d * 3 + PRIVILEGED_DIM, d).init(device);
        let critic_ln = LayerNormConfig::new(d).init(device);
        let critic_fc2 = LinearConfig::new(d, 1).init(device);

        let belief_fc1 = LinearConfig::new(d * 3, d).init(device);
        let belief_fc2 = LinearConfig::new(d, PRIVILEGED_DIM).init(device);

        RetaimNet {
            id_emb,
            global_fc,
            global_ln,
            token_fc,
            token_ln,
            encoder,
            actor_fc1,
            actor_ln,
            actor_fc2,
            critic_fc1,
            critic_ln,
            critic_fc2,
            belief_fc1,
            belief_fc2,
            gelu: Gelu::new(),
        }
    }
}

#[derive(Module, Debug)]
pub struct RetaimNet {
    id_emb: Embedding,
    global_fc: Linear,
    global_ln: LayerNorm,
    token_fc: Linear,
    token_ln: LayerNorm,
    encoder: TransformerEncoder,
    actor_fc1: Linear,
    actor_ln: LayerNorm,
    actor_fc2: Linear,
    critic_fc1: Linear,
    critic_ln: LayerNorm,
    critic_fc2: Linear,
    belief_fc1: Linear,
    belief_fc2: Linear,
    gelu: Gelu,
}

impl RetaimNet {
    /// Cast all floating-point parameters of this module to `dtype` (e.g. `F16` / `BF16` for M4 Metal).
    pub fn cast_float_dtype(self, dtype: FloatDType) -> Self {
        struct CastMapper(FloatDType);
        impl ModuleMapper for CastMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| t.cast(self.0))
            }
        }
        let mut mapper = CastMapper(dtype);
        self.map(&mut mapper)
    }

    #[inline]
    fn weight_float_dtype(&self) -> FloatDType {
        match self.global_fc.weight.val().dtype() {
            DType::F16 => FloatDType::F16,
            DType::BF16 => FloatDType::BF16,
            _ => FloatDType::F32,
        }
    }

    /// Encode `[B, ACTOR_OBS_DIM]` + `[B, 40]` token IDs into `[B, 3 * d_model]`
    /// combining `[CLS, masked_mean(board_tokens 0..32), masked_mean(history_tokens 32..40)]`
    /// with Transformer key-padding mask over empty entity/history slots.
    pub fn encode_backbone(&self, actor_obs: Tensor<2>, token_ids: Tensor<2, Int>) -> Tensor<2> {
        let w_dtype = self.weight_float_dtype();
        let actor_obs = if actor_obs.dtype() != DType::from(w_dtype) {
            actor_obs.cast(w_dtype)
        } else {
            actor_obs
        };
        let [bsz, _] = actor_obs.dims();
        let device = actor_obs.device();
        let g_feat = actor_obs.clone().slice([0..bsz, 0..GLOBAL_FEAT_DIM]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                GLOBAL_FEAT_DIM..(GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        // Feature 0 of every entity/history token is its `present` flag (0.0 or 1.0)
        let present = t_feat.clone().slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..1]); // [B, 40, 1]

        // Key-padding mask for Transformer self-attention: CLS (slot 0) is never padded (`false`);
        // empty entity/history slots (`present < 0.5`) are masked (`true`) so they never dilute attention.
        let cls_pad = Tensor::<2, Bool>::full([bsz, 1], false, &device);
        let ent_pad = present
            .clone()
            .reshape([bsz, NUM_ENTITY_TOKENS])
            .lower_elem(0.5);
        let pad_mask = Tensor::cat(vec![cls_pad, ent_pad], 1); // [B, 41]

        let g_tok = self
            .gelu
            .forward(self.global_ln.forward(self.global_fc.forward(g_feat)))
            .unsqueeze_dim::<3>(1); // [B, 1, D]

        let max_tok_id = (self.id_emb.weight.dims()[0].saturating_sub(1)) as i64;
        let id_vec = self.id_emb.forward(token_ids.clamp(0, max_tok_id)); // [B, 40, 32]
        let t_in = Tensor::cat(vec![t_feat, id_vec], 2); // [B, 40, 48]
        let e_tok = self
            .gelu
            .forward(self.token_ln.forward(self.token_fc.forward(t_in))); // [B, 40, D]

        let seq = Tensor::cat(vec![g_tok, e_tok], 1); // [B, 41, D]
        let out = self
            .encoder
            .forward(TransformerEncoderInput::new(seq).mask_pad(pad_mask));
        let d_model = out.dims()[2];

        let cls_out = out
            .clone()
            .slice([0..bsz, 0..1, 0..d_model])
            .reshape([bsz, d_model]);

        // Masked mean over board entities (tokens 0..N_BOARD) & action history (N_BOARD..40)
        const BOARD_TOKENS: usize = NUM_ENTITY_TOKENS - retaim_core::state::MAX_HISTORY;
        let board_mask = present.clone().slice([0..bsz, 0..BOARD_TOKENS, 0..1]);
        let board_denom = board_mask.clone().sum_dim(1).clamp_min(1.0); // [B, 1, 1]
        let board_mean = (out
            .clone()
            .slice([0..bsz, 1..(BOARD_TOKENS + 1), 0..d_model])
            * board_mask)
            .sum_dim(1)
            .div(board_denom)
            .reshape([bsz, d_model]);

        let hist_mask = present.slice([0..bsz, BOARD_TOKENS..NUM_ENTITY_TOKENS, 0..1]);
        let hist_denom = hist_mask.clone().sum_dim(1).clamp_min(1.0);
        let hist_mean = (out.slice([
            0..bsz,
            (BOARD_TOKENS + 1)..(NUM_ENTITY_TOKENS + 1),
            0..d_model,
        ]) * hist_mask)
            .sum_dim(1)
            .div(hist_denom)
            .reshape([bsz, d_model]);

        Tensor::cat(vec![cls_out, board_mean, hist_mean], 1) // [B, 3D]
    }

    #[inline]
    fn policy_from_repr(&self, repr: Tensor<2>, action_mask: Tensor<2>) -> Tensor<2> {
        let h = self
            .gelu
            .forward(self.actor_ln.forward(self.actor_fc1.forward(repr)));
        let mut logits = self.actor_fc2.forward(h);
        // Always run masked log_softmax in FP32 so `-1e9` penalty never overflows FP16
        if logits.dtype() != DType::F32 {
            logits = logits.cast(FloatDType::F32);
        }
        let action_mask = if action_mask.dtype() != DType::F32 {
            action_mask.cast(FloatDType::F32)
        } else {
            action_mask
        };
        let penalty = action_mask.sub_scalar(1.0f32).mul_scalar(1e9f32);
        log_softmax(logits + penalty, 1)
    }

    #[inline]
    fn belief_raw_from_repr(&self, repr: Tensor<2>) -> Tensor<2> {
        let h = self.gelu.forward(self.belief_fc1.forward(repr));
        self.belief_fc2.forward(h)
    }

    #[inline]
    fn belief_from_repr(&self, repr: Tensor<2>) -> Tensor<2> {
        let out = self.belief_raw_from_repr(repr);
        if out.dtype() != DType::F32 {
            out.cast(FloatDType::F32)
        } else {
            out
        }
    }

    #[inline]
    fn value_from_repr_and_priv(&self, repr: Tensor<2>, priv_vec: Tensor<2>) -> Tensor<1> {
        let w_dtype = self.weight_float_dtype();
        let priv_vec = if priv_vec.dtype() != DType::from(w_dtype) {
            priv_vec.cast(w_dtype)
        } else {
            priv_vec
        };
        let critic_in = Tensor::cat(vec![repr, priv_vec], 1);
        let v_h = self
            .gelu
            .forward(self.critic_ln.forward(self.critic_fc1.forward(critic_in)));
        let v = self.critic_fc2.forward(v_h).squeeze_dim::<1>(1);
        if v.dtype() != DType::F32 {
            v.cast(FloatDType::F32)
        } else {
            v
        }
    }

    /// Rollout-only forward pass `(log_probs [B, A], values [B])` — skips unused `belief_fc1/fc2`!
    pub fn forward_rollout(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let repr = self.encode_backbone(actor_obs, token_ids);
        let log_probs = self.policy_from_repr(repr.clone(), action_mask);
        let values = self.value_from_repr_and_priv(repr, critic_priv);
        (log_probs, values)
    }

    /// Masked policy log-probabilities `[B, ACTION_SPACE_SIZE]` and backbone representation.
    pub fn forward_policy(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let repr = self.encode_backbone(actor_obs, token_ids);
        let log_probs = self.policy_from_repr(repr.clone(), action_mask);
        (log_probs, repr)
    }

    /// Value-only forward pass `[B]` for GAE bootstrap (skips unused policy + belief heads).
    pub fn forward_value(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
    ) -> Tensor<1> {
        let repr = self.encode_backbone(actor_obs, token_ids);
        self.value_from_repr_and_priv(repr, critic_priv)
    }

    /// Public-information Policy + Belief-Conditioned Value `(log_probs [B, A], values [B])`
    /// for test-time Belief-PUCT search & live server play (keeps belief in weight dtype to avoid F16->F32->F16 bounce).
    pub fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let repr = self.encode_backbone(actor_obs, token_ids);
        let log_probs = self.policy_from_repr(repr.clone(), action_mask);
        let belief = self.belief_raw_from_repr(repr.clone());
        let values = self.value_from_repr_and_priv(repr, belief);
        (log_probs, values)
    }

    /// Full training forward pass returning `(log_probs [B, A], values [B], belief_pred [B, 48])`.
    pub fn forward_all(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let repr = self.encode_backbone(actor_obs, token_ids);
        let log_probs = self.policy_from_repr(repr.clone(), action_mask);
        let values = self.value_from_repr_and_priv(repr.clone(), critic_priv);
        let belief = self.belief_from_repr(repr);
        (log_probs, values, belief)
    }
}
