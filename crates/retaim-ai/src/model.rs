// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v3 Pure-Rust Perceiver Cross-Attention + Entity-Pointer Actor-Critic (`RetaimNet`):
// - Compresses 40 board+history tokens into `M = 8` learned latent slots via 1x Key-Padding-Masked
//   Cross-Attention (fused KV projection) -> 5.2x smaller attention map, zero empty-slot FFN waste.
// - `L` compact Latent Reasoning Blocks (`8 x 8` fused-QKV self-attention + Pre-RmsNorm + fused SwiGLU):
//   ~4x fewer FLOPs & ~5x less activation memory than dense 41-token TransformerEncoder.
// - AlphaStar / Cardsformer Entity-Pointer Policy Head scoring Switch(0..3), PlayCard(h, t), and
//   Tune(h) directly from their aligned character & hand entity representations (`[B, 104]`).
// - Asymmetric Oracle Critic + Auxiliary Belief Head + zero-extra-param `forward_search`.

use burn::config::Config;
use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::{
    DType, FloatDType,
    activation::{log_softmax, silu, softmax},
};
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOKEN_FEAT_DIM};

const NUM_LATENTS: usize = 8;
const MY_CHARS_START: usize = 0;
const MY_CHARS_LEN: usize = 3;
const MY_HANDS_START: usize = 6;
const MY_HANDS_LEN: usize = 10;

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

#[derive(Module, Debug)]
struct LatentBlock {
    norm1: RmsNorm,
    qkv: Linear,
    o_proj: Linear,
    norm2: RmsNorm,
    gate_up: Linear,
    down: Linear,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl LatentBlock {
    fn new(d: usize, n_heads: usize, device: &Device) -> Self {
        let head_dim = (d / n_heads.max(1)).max(1);
        let d_ff = d * 2;
        Self {
            norm1: RmsNormConfig::new(d).init(device),
            qkv: LinearConfig::new(d, d * 3).with_bias(false).init(device),
            o_proj: LinearConfig::new(d, d).with_bias(false).init(device),
            norm2: RmsNormConfig::new(d).init(device),
            gate_up: LinearConfig::new(d, d_ff * 2).with_bias(false).init(device),
            down: LinearConfig::new(d_ff, d).with_bias(false).init(device),
            n_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
        }
    }

    #[inline]
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [bsz, seq, d] = x.dims();
        let h1 = self.norm1.forward(x.clone());
        let qkv = self.qkv.forward(h1);
        let mut parts = qkv.chunk(3, 2);
        let v = parts
            .pop()
            .unwrap()
            .reshape([bsz, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = parts
            .pop()
            .unwrap()
            .reshape([bsz, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let q = parts
            .pop()
            .unwrap()
            .reshape([bsz, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(self.scale);
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([bsz, seq, d]);
        let x = x + self.o_proj.forward(ctx);

        let h2 = self.norm2.forward(x.clone());
        let mut gu = self.gate_up.forward(h2).chunk(2, 2);
        let up = gu.pop().unwrap();
        let gate = gu.pop().unwrap();
        let ff = self.down.forward(silu(gate) * up);
        x + ff
    }
}

impl RetaimNetConfig {
    pub fn init(&self, device: &Device) -> RetaimNet {
        let d = self.d_model;
        let n_heads = self.n_heads.max(1);
        let head_dim = (d / n_heads).max(1);

        let id_emb = EmbeddingConfig::new(self.vocab_size, 32).init(device);
        let global_fc = LinearConfig::new(GLOBAL_FEAT_DIM, d).init(device);
        let global_norm = RmsNormConfig::new(d).init(device);
        let token_fc = LinearConfig::new(TOKEN_FEAT_DIM + 32, d).init(device);
        let token_norm = RmsNormConfig::new(d).init(device);

        // Perceiver Cross-Attention: M=8 learned latent queries attending over 40 entity tokens
        let latent_queries = EmbeddingConfig::new(NUM_LATENTS, d).init(device);
        let cross_q_norm = RmsNormConfig::new(d).init(device);
        let cross_kv_norm = RmsNormConfig::new(d).init(device);
        let cross_q = LinearConfig::new(d, d).with_bias(false).init(device);
        let cross_kv = LinearConfig::new(d, d * 2).with_bias(false).init(device);
        let cross_o = LinearConfig::new(d, d).with_bias(false).init(device);

        let blocks = (0..self.n_layers)
            .map(|_| LatentBlock::new(d, n_heads, device))
            .collect();

        // Pooled context `[g_ctx, latents.mean(1)] -> D`
        let ctx_fc = LinearConfig::new(d * 2, d).init(device);
        let ctx_norm = RmsNormConfig::new(d).init(device);

        // Entity-Pointer Policy Heads (exact `[B, 104]` alignment):
        // [0..3]: Switch(0..3) from my_chars[0..3]
        // [3..7]: UseSkill(0..4) from ctx
        // [7..47]: PlayCard(h=0..10, t=0..4) from my_hands[0..10]
        // [47..57]: Tune(h=0..10) from my_hands[0..10]
        // [57..104]: DeclareEnd + Mulligan + Reroll (47) from ctx
        let ptr_switch = LinearConfig::new(d, 1).init(device);
        let head_skill = LinearConfig::new(d, 4).init(device);
        let ptr_play = LinearConfig::new(d, 4).init(device);
        let ptr_tune = LinearConfig::new(d, 1).init(device);
        let head_meta = LinearConfig::new(d, ACTION_SPACE_SIZE - 57).init(device);

        let critic_fc1 = LinearConfig::new(d + PRIVILEGED_DIM, d).init(device);
        let critic_norm = RmsNormConfig::new(d).init(device);
        let critic_fc2 = LinearConfig::new(d, 1).init(device);

        let belief_fc1 = LinearConfig::new(d, d).init(device);
        let belief_fc2 = LinearConfig::new(d, PRIVILEGED_DIM).init(device);

        RetaimNet {
            id_emb,
            global_fc,
            global_norm,
            token_fc,
            token_norm,
            latent_queries,
            cross_q_norm,
            cross_kv_norm,
            cross_q,
            cross_kv,
            cross_o,
            blocks,
            ctx_fc,
            ctx_norm,
            ptr_switch,
            head_skill,
            ptr_play,
            ptr_tune,
            head_meta,
            critic_fc1,
            critic_norm,
            critic_fc2,
            belief_fc1,
            belief_fc2,
            n_heads,
            head_dim,
            cross_scale: (head_dim as f32).sqrt().recip(),
        }
    }
}

#[derive(Module, Debug)]
pub struct RetaimNet {
    id_emb: Embedding,
    global_fc: Linear,
    global_norm: RmsNorm,
    token_fc: Linear,
    token_norm: RmsNorm,
    latent_queries: Embedding,
    cross_q_norm: RmsNorm,
    cross_kv_norm: RmsNorm,
    cross_q: Linear,
    cross_kv: Linear,
    cross_o: Linear,
    blocks: Vec<LatentBlock>,
    ctx_fc: Linear,
    ctx_norm: RmsNorm,
    ptr_switch: Linear,
    head_skill: Linear,
    ptr_play: Linear,
    ptr_tune: Linear,
    head_meta: Linear,
    critic_fc1: Linear,
    critic_norm: RmsNorm,
    critic_fc2: Linear,
    belief_fc1: Linear,
    belief_fc2: Linear,
    n_heads: usize,
    head_dim: usize,
    cross_scale: f32,
}

impl RetaimNet {
    /// Cast all floating-point parameters of this module to `dtype` (e.g. `BF16` / `F16` on GPU).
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

    /// Encode `[B, ACTOR_OBS_DIM]` + `[B, 40]` token IDs into `(ctx [B, D], e_tok [B, 40, D])`.
    fn encode_backbone_with_entities(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
    ) -> (Tensor<2>, Tensor<3>) {
        let w_dtype = self.weight_float_dtype();
        let actor_obs = if actor_obs.dtype() != DType::from(w_dtype) {
            actor_obs.cast(w_dtype)
        } else {
            actor_obs
        };
        let [bsz, _] = actor_obs.dims();
        let g_feat = actor_obs.clone().slice([0..bsz, 0..GLOBAL_FEAT_DIM]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                GLOBAL_FEAT_DIM..(GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        let present = t_feat.clone().slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..1]); // [B, 40, 1]
        let ent_pad = present
            .reshape([bsz, 1, 1, NUM_ENTITY_TOKENS])
            .lower_elem(0.5);

        let g_ctx = silu(self.global_norm.forward(self.global_fc.forward(g_feat))); // [B, D]
        let d = g_ctx.dims()[1];

        let max_tok_id = (self.id_emb.weight.dims()[0].saturating_sub(1)) as i64;
        let id_vec = self.id_emb.forward(token_ids.clamp(0, max_tok_id)); // [B, 40, 32]
        let t_in = Tensor::cat(vec![t_feat, id_vec], 2); // [B, 40, 48]
        let e_tok = silu(self.token_norm.forward(self.token_fc.forward(t_in))); // [B, 40, D]

        // 1x Perceiver Cross-Attention: [B, 8, D] queries <- [B, 40, D] keys/values
        let base_q = self.latent_queries.weight.val().unsqueeze_dim::<3>(0); // [1, 8, D]
        let lat0 = base_q + g_ctx.clone().unsqueeze_dim::<3>(1); // [B, 8, D]

        let q = self
            .cross_q
            .forward(self.cross_q_norm.forward(lat0.clone()))
            .reshape([bsz, NUM_LATENTS, self.n_heads, self.head_dim])
            .swap_dims(1, 2); // [B, H, 8, Dh]
        let mut kv = self
            .cross_kv
            .forward(self.cross_kv_norm.forward(e_tok.clone()))
            .chunk(2, 2);
        let v = kv
            .pop()
            .unwrap()
            .reshape([bsz, NUM_ENTITY_TOKENS, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = kv
            .pop()
            .unwrap()
            .reshape([bsz, NUM_ENTITY_TOKENS, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let mask_val = if w_dtype == FloatDType::F16 {
            -1e4f32
        } else {
            -1e9f32
        };
        let scores = q
            .matmul(k.swap_dims(2, 3))
            .mul_scalar(self.cross_scale)
            .mask_fill(ent_pad, mask_val);
        let attn = softmax(scores, 3);
        let cross_out = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([bsz, NUM_LATENTS, d]);
        let mut lat = lat0 + self.cross_o.forward(cross_out);

        for blk in &self.blocks {
            lat = blk.forward(lat);
        }

        let lat_mean = lat.mean_dim(1).reshape([bsz, d]);
        let ctx = silu(
            self.ctx_norm
                .forward(self.ctx_fc.forward(Tensor::cat(vec![g_ctx, lat_mean], 1))),
        );
        (ctx, e_tok)
    }

    #[inline]
    fn policy_from_ctx_and_entities(
        &self,
        ctx: Tensor<2>,
        e_tok: Tensor<3>,
        action_mask: Tensor<2>,
    ) -> Tensor<2> {
        let [bsz, d] = ctx.dims();
        let ctx_3 = ctx.clone().unsqueeze_dim::<3>(1); // [B, 1, D]

        // Entity-Pointer alignment: Switch(0..3) uses my_chars[0..3], PlayCard/Tune use my_hands[0..10]
        let my_chars = e_tok.clone().slice([
            0..bsz,
            MY_CHARS_START..(MY_CHARS_START + MY_CHARS_LEN),
            0..d,
        ]);
        let sw_logits = self
            .ptr_switch
            .forward(silu(my_chars + ctx_3.clone()))
            .reshape([bsz, MY_CHARS_LEN]); // [B, 3]

        let skill_logits = self.head_skill.forward(ctx.clone()); // [B, 4]

        let my_hands = e_tok.slice([
            0..bsz,
            MY_HANDS_START..(MY_HANDS_START + MY_HANDS_LEN),
            0..d,
        ]);
        let hand_ctx = silu(my_hands + ctx_3);
        let play_logits = self
            .ptr_play
            .forward(hand_ctx.clone())
            .reshape([bsz, MY_HANDS_LEN * 4]); // [B, 40]
        let tune_logits = self.ptr_tune.forward(hand_ctx).reshape([bsz, MY_HANDS_LEN]); // [B, 10]

        let meta_logits = self.head_meta.forward(ctx); // [B, 47]

        let mut logits = Tensor::cat(
            vec![
                sw_logits,
                skill_logits,
                play_logits,
                tune_logits,
                meta_logits,
            ],
            1,
        );
        // Always run masked log_softmax in FP32 so `-1e9` penalty never overflows FP16/BF16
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
    fn belief_raw_from_ctx(&self, ctx: Tensor<2>) -> Tensor<2> {
        let h = silu(self.belief_fc1.forward(ctx));
        self.belief_fc2.forward(h)
    }

    #[inline]
    fn belief_from_ctx(&self, ctx: Tensor<2>) -> Tensor<2> {
        let out = self.belief_raw_from_ctx(ctx);
        if out.dtype() != DType::F32 {
            out.cast(FloatDType::F32)
        } else {
            out
        }
    }

    #[inline]
    fn value_from_ctx_and_priv(&self, ctx: Tensor<2>, priv_vec: Tensor<2>) -> Tensor<1> {
        let w_dtype = self.weight_float_dtype();
        let priv_vec = if priv_vec.dtype() != DType::from(w_dtype) {
            priv_vec.cast(w_dtype)
        } else {
            priv_vec
        };
        let critic_in = Tensor::cat(vec![ctx, priv_vec], 1);
        let v_h = silu(self.critic_norm.forward(self.critic_fc1.forward(critic_in)));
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
        let (ctx, e_tok) = self.encode_backbone_with_entities(actor_obs, token_ids);
        let log_probs = self.policy_from_ctx_and_entities(ctx.clone(), e_tok, action_mask);
        let values = self.value_from_ctx_and_priv(ctx, critic_priv);
        (log_probs, values)
    }

    /// Masked policy log-probabilities `[B, ACTION_SPACE_SIZE]` and pooled context.
    pub fn forward_policy(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let (ctx, e_tok) = self.encode_backbone_with_entities(actor_obs, token_ids);
        let log_probs = self.policy_from_ctx_and_entities(ctx.clone(), e_tok, action_mask);
        (log_probs, ctx)
    }

    /// Value-only forward pass `[B]` for GAE bootstrap (skips unused policy + belief heads).
    pub fn forward_value(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
    ) -> Tensor<1> {
        let (ctx, _) = self.encode_backbone_with_entities(actor_obs, token_ids);
        self.value_from_ctx_and_priv(ctx, critic_priv)
    }

    /// Public-information Policy + Belief-Conditioned Value `(log_probs [B, A], values [B])`
    /// for test-time Belief-PUCT search & live server play.
    pub fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (ctx, e_tok) = self.encode_backbone_with_entities(actor_obs, token_ids);
        let log_probs = self.policy_from_ctx_and_entities(ctx.clone(), e_tok, action_mask);
        let belief = self.belief_raw_from_ctx(ctx.clone());
        let values = self.value_from_ctx_and_priv(ctx, belief);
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
        let (ctx, e_tok) = self.encode_backbone_with_entities(actor_obs, token_ids);
        let log_probs = self.policy_from_ctx_and_entities(ctx.clone(), e_tok, action_mask);
        let values = self.value_from_ctx_and_priv(ctx.clone(), critic_priv);
        let belief = self.belief_from_ctx(ctx);
        (log_probs, values, belief)
    }
}
