// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Pure-Rust Entity-Centric Transformer with Asymmetric Actor-Critic & Auxiliary Belief Head
// built on Burn 0.22 (backend-agnostic runtime `Device`: Flex CPU / M4 Metal / GCP CUDA + CubeCL Fusion).

use burn::config::Config;
use burn::module::Module;
use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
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

        let actor_fc1 = LinearConfig::new(d * 2, d).init(device);
        let actor_fc2 = LinearConfig::new(d, ACTION_SPACE_SIZE).init(device);

        let critic_fc1 = LinearConfig::new(d * 2 + PRIVILEGED_DIM, d).init(device);
        let critic_fc2 = LinearConfig::new(d, 1).init(device);

        let belief_head = LinearConfig::new(d * 2, PRIVILEGED_DIM).init(device);

        RetaimNet {
            id_emb,
            global_fc,
            global_ln,
            token_fc,
            token_ln,
            encoder,
            actor_fc1,
            actor_fc2,
            critic_fc1,
            critic_fc2,
            belief_head,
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
    actor_fc2: Linear,
    critic_fc1: Linear,
    critic_fc2: Linear,
    belief_head: Linear,
    gelu: Gelu,
}

impl RetaimNet {
    /// Encode `[B, ACTOR_OBS_DIM]` + `[B, 32]` token IDs into `[B, 2 * d_model]`.
    pub fn encode_backbone(&self, actor_obs: Tensor<2>, token_ids: Tensor<2, Int>) -> Tensor<2> {
        let [bsz, _] = actor_obs.dims();
        let g_feat = actor_obs.clone().slice([0..bsz, 0..GLOBAL_FEAT_DIM]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                GLOBAL_FEAT_DIM..(GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        let g_tok = self
            .gelu
            .forward(self.global_ln.forward(self.global_fc.forward(g_feat)))
            .unsqueeze_dim::<3>(1); // [B, 1, D]

        let id_vec = self.id_emb.forward(token_ids.clamp(0, 4499)); // [B, T, 32]
        let t_in = Tensor::cat(vec![t_feat, id_vec], 2); // [B, T, 48]
        let e_tok = self
            .gelu
            .forward(self.token_ln.forward(self.token_fc.forward(t_in))); // [B, T, D]

        let seq = Tensor::cat(vec![g_tok, e_tok], 1); // [B, T+1, D]
        let out = self.encoder.forward(TransformerEncoderInput::new(seq));
        let d_model = out.dims()[2];

        let cls_out = out
            .clone()
            .slice([0..bsz, 0..1, 0..d_model])
            .reshape([bsz, d_model]);
        let ent_mean = out
            .slice([0..bsz, 1..(NUM_ENTITY_TOKENS + 1), 0..d_model])
            .mean_dim(1)
            .reshape([bsz, d_model]);

        Tensor::cat(vec![cls_out, ent_mean], 1) // [B, 2D]
    }

    /// Masked policy log-probabilities `[B, ACTION_SPACE_SIZE]` and backbone representation.
    pub fn forward_policy(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let repr = self.encode_backbone(actor_obs, token_ids);
        let h = self.gelu.forward(self.actor_fc1.forward(repr.clone()));
        let logits = self.actor_fc2.forward(h);
        let penalty = (Tensor::ones_like(&action_mask) - action_mask).mul_scalar(-1e9f32);
        let masked_logits = logits + penalty;
        let log_probs = log_softmax(masked_logits, 1);
        (log_probs, repr)
    }

    /// Full forward pass returning `(log_probs [B, A], values [B], belief_pred [B, 48])`.
    pub fn forward_all(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let (log_probs, repr) = self.forward_policy(actor_obs, token_ids, action_mask);
        let critic_in = Tensor::cat(vec![repr.clone(), critic_priv], 1);
        let v_h = self.gelu.forward(self.critic_fc1.forward(critic_in));
        let values = self.critic_fc2.forward(v_h).squeeze_dim::<1>(1);
        let belief = self.belief_head.forward(repr);
        (log_probs, values, belief)
    }
}
