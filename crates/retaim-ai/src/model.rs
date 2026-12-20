// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v4.0 Pure-Rust PerceiverIO + Dual-Bank Entity-Pointer Actor-Critic (`RetaimNet`):
// - Shared multi-ID entity embedding (`VOCAB_SIZE = 5400`) across 80 unified entity tokens + 24 character
//   equipment sidecar slots (`equip_slot_emb [4, 32]` fused into character tokens `[0..6]`).
// - Perceiver Cross-Encode (`80 -> M`, `M = 8` for `d <= 128`, `M = 12` for `d > 128`) with
//   contiguous pre-swap QK-Norm (`RmsNorm(head_dim)` before `.swap_dims(1, 2)` for Burn 0.22 CubeCL
//   `line_size = 4` fusion) and FP32-safe attention softmax when `w_dtype == F16`.
// - `L` Latent Reasoning Blocks (`M x M` QK-Norm self-attention + Pre-RmsNorm + fused SwiGLU).
// - 1x Action-Only PerceiverIO Cross-Decode (`M -> 20`: `my_chars[0..3]`, `opp_chars[0..3]`,
//   `my_hands[0..10]`, `active_skills[0..4]`).
// - Dual-Bank Bilinear Card x Target Entity Pointer (`d_ptr = 32`, routed by hand feature `[14]`
//   `is_opp_target`) + Active-Skill-Embedding Pointer (`ptr_skill`).
// - Decoupled Public Value Head (`V_pub(ctx)`) for zero-covariate-shift test-time search,
//   Asymmetric Oracle Critic (`V_oracle(ctx, priv)`), and Permutation-Invariant Belief Head (`[B, 64]`).

use burn::config::Config;
use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{
    DType, FloatDType,
    activation::{log_softmax, silu, softmax},
};
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{
    ACTIVE_SKILLS_TOK_START, CHAR_EQUIP_SLOTS, GLOBAL_FEAT_DIM, MY_CHARS_TOK_START,
    MY_HANDS_TOK_START, NUM_ENTITY_TOKENS, OPP_CHARS_TOK_START, PRIVILEGED_DIM, TOKEN_FEAT_DIM,
    VOCAB_SIZE,
};

const ACTION_DECODE_TOKENS: usize = 20; // my_chars[0..3] + opp_chars[3..6] + my_hands[6..16] + active_skills[16..20]
const MY_CHARS_LEN: usize = 3;
const OPP_CHARS_LEN: usize = 3;
const MY_HANDS_LEN: usize = 10;
const ACTIVE_SKILLS_LEN: usize = 4;
const PTR_DIM: usize = 32;
const HAND_OPP_TARGET_FEAT_IDX: usize = 14;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitKMode {
    Off,
    Infer,
    Train,
}

#[inline]
fn cuda_split_k_groups() -> usize {
    #[cfg(feature = "cuda")]
    {
        static SPLIT_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *SPLIT_K.get_or_init(|| {
            std::env::var("RETAIM_CUDA_SPLIT_K")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(64)
                .max(1)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        1
    }
}

#[inline]
fn cuda_infer_split_k_groups() -> usize {
    #[cfg(feature = "cuda")]
    {
        static INFER_SPLIT_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *INFER_SPLIT_K.get_or_init(|| {
            std::env::var("RETAIM_CUDA_INFER_SPLIT_K")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

#[inline]
fn cuda_target_m() -> usize {
    #[cfg(feature = "cuda")]
    {
        static TARGET_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *TARGET_M.get_or_init(|| {
            std::env::var("RETAIM_CUDA_TARGET_M")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

#[inline]
fn split_k_mode(pure_lowp_infer: bool) -> SplitKMode {
    if !cfg!(feature = "cuda") {
        SplitKMode::Off
    } else if pure_lowp_infer {
        if cuda_infer_split_k_groups() > 1 {
            SplitKMode::Infer
        } else {
            SplitKMode::Off
        }
    } else {
        SplitKMode::Train
    }
}

#[inline]
fn pick_split_k(rows: usize, mode: SplitKMode, d_in: usize, d_out: usize) -> usize {
    let max_g = match mode {
        SplitKMode::Off => return 1,
        SplitKMode::Train => {
            let cfg_g = cuda_split_k_groups();
            if cfg_g <= 1 || rows < 2048 {
                return 1;
            }
            // If RETAIM_CUDA_TARGET_M > 0, allow larger g on large-S layers (token_fc/cross_kv)
            // capped so intermediate dW `[g, d_in, d_out]` stays <= 256 MiB (BF16/F16 = 2 bytes).
            let target_m = cuda_target_m();
            if target_m > 0 {
                let elem_bytes = 2usize;
                let max_vram_g =
                    (256 * 1024 * 1024) / (d_in.max(1) * d_out.max(1) * elem_bytes).max(1);
                let vram_pow2 = if max_vram_g >= 1 {
                    1usize << max_vram_g.ilog2()
                } else {
                    1
                };
                let desired = rows.div_ceil(target_m).next_power_of_two();
                desired.max(cfg_g).min(vram_pow2)
            } else {
                cfg_g
            }
        }
        SplitKMode::Infer => {
            let cfg_g = cuda_infer_split_k_groups();
            if cfg_g <= 1 || rows < 2048 {
                return 1;
            }
            let target_m = cuda_target_m();
            if target_m > 0 {
                rows.div_ceil(target_m).next_power_of_two().min(cfg_g)
            } else {
                cfg_g
            }
        }
    };
    let mut g = max_g;
    while g > 1 {
        if rows.is_multiple_of(g) && rows / g >= 32 {
            return g;
        }
        g /= 2;
    }
    1
}

#[inline]
fn add_bias_split_k(
    out: Tensor<3>,
    bias: &Param<Tensor<1>>,
    g: usize,
    d_out: usize,
    mode: SplitKMode,
) -> Tensor<3> {
    if mode == SplitKMode::Train {
        // Force a 2-stage parallel reduction in backward:
        // 1) `out + b_g` broadcasts only over dim 1 (`b/g` rows) -> `sum_dim(1)` across `g * d_out` parallel lanes.
        // 2) `ones([g, 1]) @ bias([1, d_out])` backward is `[1, g] @ [g, d_out]` GEMM.
        // Eliminates Burn's `float_sum_dims(&[0, 1])` single-warp `G=1x1x1` kernel!
        let w_dtype = match out.dtype() {
            DType::F16 => FloatDType::F16,
            DType::BF16 => FloatDType::BF16,
            _ => FloatDType::F32,
        };
        let ones = Tensor::<2>::ones([g, 1], &out.device()).cast(w_dtype);
        let b_g = ones
            .matmul(bias.val().reshape([1, d_out]))
            .reshape([g, 1, d_out]);
        out + b_g
    } else {
        out + bias.val().reshape([1, 1, d_out])
    }
}

#[inline]
fn cuda_fused_infer() -> bool {
    #[cfg(feature = "cuda")]
    {
        static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FUSED.get_or_init(|| {
            std::env::var("RETAIM_CUDA_FUSED_INFER")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

#[inline]
fn linear_2d(lin: &Linear, x: Tensor<2>, mode: SplitKMode) -> Tensor<2> {
    if mode != SplitKMode::Off {
        let [b, d_in] = x.dims();
        let d_out = lin.weight.dims()[1];
        let g = pick_split_k(b, mode, d_in, d_out);
        if g > 1 {
            let x3 = x.reshape([g, b / g, d_in]);
            let w3 = lin.weight.val().unsqueeze_dim::<3>(0);
            let mut out = x3.matmul(w3);
            if let Some(bias) = &lin.bias {
                out = add_bias_split_k(out, bias, g, d_out, mode);
            }
            return out.reshape([b, d_out]);
        }
    }
    lin.forward(x)
}

#[inline]
fn linear_3d(lin: &Linear, x: Tensor<3>, mode: SplitKMode) -> Tensor<3> {
    let [b, s, d_in] = x.dims();
    let n = b * s;
    let d_out = lin.weight.dims()[1];
    if mode != SplitKMode::Off {
        let g = pick_split_k(n, mode, d_in, d_out);
        if g > 1 {
            let x3 = x.reshape([g, n / g, d_in]);
            let w3 = lin.weight.val().unsqueeze_dim::<3>(0);
            let mut out = x3.matmul(w3);
            if let Some(bias) = &lin.bias {
                out = add_bias_split_k(out, bias, g, d_out, mode);
            }
            return out.reshape([b, s, d_out]);
        }
    }
    lin.forward(x.reshape([n, d_in])).reshape([b, s, d_out])
}

#[inline]
fn linear_3d_split2(lin: &Linear, x: Tensor<3>, mode: SplitKMode) -> (Tensor<3>, Tensor<3>) {
    debug_assert!(lin.bias.is_none());
    let [b, s, d_in] = x.dims();
    let [_, d_tot] = lin.weight.dims();
    let d_half = d_tot / 2;
    let n = b * s;
    let w = lin.weight.val();
    if mode != SplitKMode::Off {
        let g = pick_split_k(n, mode, d_in, d_half);
        if g > 1 {
            let x3 = x.reshape([g, n / g, d_in]);
            let w0 = w.clone().slice([0..d_in, 0..d_half]).unsqueeze_dim::<3>(0);
            let w1 = w.slice([0..d_in, d_half..d_tot]).unsqueeze_dim::<3>(0);
            return (
                x3.clone().matmul(w0).reshape([b, s, d_half]),
                x3.matmul(w1).reshape([b, s, d_half]),
            );
        }
    }
    let x2 = x.reshape([n, d_in]);
    let w0 = w.clone().slice([0..d_in, 0..d_half]);
    let w1 = w.slice([0..d_in, d_half..d_tot]);
    (
        x2.clone().matmul(w0).reshape([b, s, d_half]),
        x2.matmul(w1).reshape([b, s, d_half]),
    )
}

#[inline]
fn linear_3d_split3(
    lin: &Linear,
    x: Tensor<3>,
    mode: SplitKMode,
) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
    debug_assert!(lin.bias.is_none());
    let [b, s, d_in] = x.dims();
    let [_, d_tot] = lin.weight.dims();
    let d_third = d_tot / 3;
    let n = b * s;
    let w = lin.weight.val();
    if mode != SplitKMode::Off {
        let g = pick_split_k(n, mode, d_in, d_third);
        if g > 1 {
            let x3 = x.reshape([g, n / g, d_in]);
            let w0 = w.clone().slice([0..d_in, 0..d_third]).unsqueeze_dim::<3>(0);
            let w1 = w
                .clone()
                .slice([0..d_in, d_third..(d_third * 2)])
                .unsqueeze_dim::<3>(0);
            let w2 = w
                .slice([0..d_in, (d_third * 2)..d_tot])
                .unsqueeze_dim::<3>(0);
            return (
                x3.clone().matmul(w0).reshape([b, s, d_third]),
                x3.clone().matmul(w1).reshape([b, s, d_third]),
                x3.matmul(w2).reshape([b, s, d_third]),
            );
        }
    }
    let x2 = x.reshape([n, d_in]);
    let w0 = w.clone().slice([0..d_in, 0..d_third]);
    let w1 = w.clone().slice([0..d_in, d_third..(d_third * 2)]);
    let w2 = w.slice([0..d_in, (d_third * 2)..d_tot]);
    (
        x2.clone().matmul(w0).reshape([b, s, d_third]),
        x2.clone().matmul(w1).reshape([b, s, d_third]),
        x2.matmul(w2).reshape([b, s, d_third]),
    )
}

#[inline]
fn fast_rms_norm<const D: usize>(x: Tensor<D>, pure_f16_infer: bool) -> Tensor<D> {
    let dtype = x.dtype();
    if dtype == DType::F16 {
        let inv_rms = if pure_f16_infer {
            // Pure-F16 inference (no backward): scale by 0.25 to avoid F16 square overflow up to
            // |x| = 1023 while CubeCL `mean_dim` accumulates in F32.
            let mean_sq_scaled = x.clone().mul_scalar(0.25f32).square().mean_dim(D - 1);
            (mean_sq_scaled.cast(FloatDType::F32).mul_scalar(16.0f32) + 1e-5f32)
                .sqrt()
                .recip()
                .cast(FloatDType::F16)
        } else {
            // AMP training: keep `mean_sq` in F32 so `d(mean_sq)` never casts `inv_rms^3` back to
            // F16 before multiplying by `2 * x / D`.
            let mean_sq = x.clone().cast(FloatDType::F32).square().mean_dim(D - 1);
            (mean_sq + 1e-5f32).sqrt().recip().cast(FloatDType::F16)
        };
        x * inv_rms
    } else {
        let mean_sq = x.clone().square().mean_dim(D - 1);
        let inv_rms = (mean_sq + 1e-5f32).sqrt().recip();
        x * inv_rms
    }
}

#[inline]
fn safe_attn_softmax(scores: Tensor<4>, w_dtype: FloatDType) -> Tensor<4> {
    if w_dtype == FloatDType::F16 {
        softmax(scores.cast(FloatDType::F32), 3).cast(FloatDType::F16)
    } else {
        softmax(scores, 3)
    }
}

#[derive(Config, Debug)]
pub struct RetaimNetConfig {
    #[config(default = 5400)]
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
    qkv: Linear,
    o_proj: Linear,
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
            qkv: LinearConfig::new(d, d * 3).with_bias(false).init(device),
            o_proj: LinearConfig::new(d, d).with_bias(false).init(device),
            gate_up: LinearConfig::new(d, d_ff * 2).with_bias(false).init(device),
            down: LinearConfig::new(d_ff, d).with_bias(false).init(device),
            n_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
        }
    }

    #[inline]
    fn forward(
        &self,
        x: Tensor<3>,
        w_dtype: FloatDType,
        pure_f16_infer: bool,
        pure_lowp_infer: bool,
    ) -> Tensor<3> {
        let [bsz, seq, d] = x.dims();
        let use_fused_infer = pure_f16_infer || (pure_lowp_infer && cuda_fused_infer());
        let split_k = split_k_mode(pure_lowp_infer);
        let h1 = fast_rms_norm(x.clone(), pure_f16_infer);
        let (q_raw, k_raw, v_raw) = if use_fused_infer {
            let qkv = linear_3d(&self.qkv, h1, split_k);
            let mut parts = qkv.chunk(3, 2);
            let v = parts.pop().unwrap();
            let k = parts.pop().unwrap();
            let q = parts.pop().unwrap();
            (q, k, v)
        } else {
            linear_3d_split3(&self.qkv, h1, split_k)
        };
        let v = v_raw
            .reshape([bsz, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        // Apply QK-Norm BEFORE `.swap_dims(1, 2)` on contiguous `[B, S, H, Dh]` for CubeCL line_size=4 fusion
        let k = fast_rms_norm(
            k_raw.reshape([bsz, seq, self.n_heads, self.head_dim]),
            pure_f16_infer,
        )
        .swap_dims(1, 2);
        let q = fast_rms_norm(
            q_raw.reshape([bsz, seq, self.n_heads, self.head_dim]),
            pure_f16_infer,
        )
        .swap_dims(1, 2);

        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(self.scale);
        let attn = safe_attn_softmax(scores, w_dtype);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([bsz, seq, d]);
        let x = x + linear_3d(&self.o_proj, ctx, split_k);

        let h2 = fast_rms_norm(x.clone(), pure_f16_infer);
        let (gate, up) = if use_fused_infer {
            let mut gu = linear_3d(&self.gate_up, h2, split_k).chunk(2, 2);
            let up = gu.pop().unwrap();
            let gate = gu.pop().unwrap();
            (gate, up)
        } else {
            linear_3d_split2(&self.gate_up, h2, split_k)
        };
        let ff = linear_3d(&self.down, silu(gate) * up, split_k);
        x + ff
    }
}

impl RetaimNetConfig {
    pub fn init(&self, device: &Device) -> RetaimNet {
        let d = self.d_model;
        let n_heads = self.n_heads.max(1);
        let head_dim = (d / n_heads).max(1);
        let num_latents = if d <= 128 { 8 } else { 12 };
        let vocab_size = self.vocab_size.max(VOCAB_SIZE);

        let id_emb = EmbeddingConfig::new(vocab_size, 32).init(device);
        let equip_slot_emb = EmbeddingConfig::new(4, 32).init(device);
        let char_equip_fc = LinearConfig::new(32, d).with_bias(false).init(device);

        let global_fc = LinearConfig::new(GLOBAL_FEAT_DIM, d).init(device);
        let token_fc = LinearConfig::new(TOKEN_FEAT_DIM + 32, d)
            .with_bias(false)
            .init(device);

        // Perceiver Cross-Encode: M learned latent queries attending over 64 entity tokens
        let latent_queries = EmbeddingConfig::new(num_latents, d).init(device);
        let cross_q = LinearConfig::new(d, d).with_bias(false).init(device);
        let cross_kv = LinearConfig::new(d, d * 2).with_bias(false).init(device);
        let cross_o = LinearConfig::new(d, d).with_bias(false).init(device);

        let blocks = (0..self.n_layers)
            .map(|_| LatentBlock::new(d, n_heads, device))
            .collect();

        // 1x Action-Only PerceiverIO Cross-Decode: 20 action entities attending over M latents
        let dec_q = LinearConfig::new(d, d).with_bias(false).init(device);
        let dec_kv = LinearConfig::new(d, d * 2).with_bias(false).init(device);
        let dec_o = LinearConfig::new(d, d).with_bias(false).init(device);

        // Pooled context `[g_ctx, latents.mean(1)] -> D`
        let ctx_fc = LinearConfig::new(d * 2, d).init(device);

        // Entity-Pointer Policy Heads (exact `[B, 110]` alignment):
        // [0..3]:    Switch(0..3) from decoded my_chars[0..3]
        // [3..7]:    UseSkill(0..4) from decoded active_skills[0..4] (Active-Skill-Embedding Pointer)
        // [7..47]:   PlayCard(h=0..10, t=0..4) via CMMA-aligned `ptr_card_q` (`32`) + `ptr_hand_scalars` (`2`)
        // [47..57]:  Tune(h=0..10) from `ptr_hand_scalars`
        // [57..110]: DeclareEnd + Mulligan + Reroll + SelectChoice + Technique (53) from ctx
        let ptr_switch = LinearConfig::new(d, 1).with_bias(false).init(device);
        let ptr_skill = LinearConfig::new(d, 1).with_bias(false).init(device);
        let ptr_card_q = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_hand_scalars = LinearConfig::new(d, 2).with_bias(false).init(device);
        let ptr_my_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_opp_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let head_meta = LinearConfig::new(d, ACTION_SPACE_SIZE - 57).init(device);

        // Decoupled Public Value Head (`V_pub(ctx)`) for zero-covariate-shift test-time search
        let pub_val_fc1 = LinearConfig::new(d, d).init(device);
        let pub_val_fc2 = LinearConfig::new(d, 1).init(device);

        // Asymmetric Oracle Critic (`V_oracle(ctx, priv)`)
        let critic_fc1 = LinearConfig::new(d + PRIVILEGED_DIM, d).init(device);
        let critic_fc2 = LinearConfig::new(d, 1).init(device);

        // Permutation-Invariant Belief Head (`[B, 64]`)
        let belief_fc1 = LinearConfig::new(d, d).init(device);
        let belief_fc2 = LinearConfig::new(d, PRIVILEGED_DIM).init(device);

        RetaimNet {
            id_emb,
            equip_slot_emb,
            char_equip_fc,
            global_fc,
            token_fc,
            latent_queries,
            cross_q,
            cross_kv,
            cross_o,
            blocks,
            dec_q,
            dec_kv,
            dec_o,
            ctx_fc,
            ptr_switch,
            ptr_skill,
            ptr_card_q,
            ptr_hand_scalars,
            ptr_my_k,
            ptr_opp_k,
            head_meta,
            pub_val_fc1,
            pub_val_fc2,
            critic_fc1,
            critic_fc2,
            belief_fc1,
            belief_fc2,
            num_latents,
            n_heads,
            head_dim,
            cross_scale: (head_dim as f32).sqrt().recip(),
            ptr_scale: (PTR_DIM as f32).sqrt().recip(),
        }
    }
}

#[derive(Module, Debug)]
pub struct RetaimNet {
    id_emb: Embedding,
    equip_slot_emb: Embedding,
    char_equip_fc: Linear,
    global_fc: Linear,
    token_fc: Linear,
    latent_queries: Embedding,
    cross_q: Linear,
    cross_kv: Linear,
    cross_o: Linear,
    blocks: Vec<LatentBlock>,
    dec_q: Linear,
    dec_kv: Linear,
    dec_o: Linear,
    ctx_fc: Linear,
    ptr_switch: Linear,
    ptr_skill: Linear,
    ptr_card_q: Linear,
    ptr_hand_scalars: Linear,
    ptr_my_k: Linear,
    ptr_opp_k: Linear,
    head_meta: Linear,
    pub_val_fc1: Linear,
    pub_val_fc2: Linear,
    critic_fc1: Linear,
    critic_fc2: Linear,
    belief_fc1: Linear,
    belief_fc2: Linear,
    num_latents: usize,
    n_heads: usize,
    head_dim: usize,
    cross_scale: f32,
    ptr_scale: f32,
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

    /// Create an AMP compute view of this model: casts compute weights to `dtype` (`F16`/`BF16`)
    /// while keeping `id_emb` in `F32` so GPU `gather` backward uses hardware `F32` atomic scatter.
    /// `Param::map` preserves `ParamId` and records differentiable `Cast` ops in Autodiff.
    pub fn cast_amp_compute(&self, dtype: FloatDType) -> Self {
        struct AmpMapper {
            dtype: FloatDType,
            emb_id: ParamId,
        }
        impl ModuleMapper for AmpMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if param.id == self.emb_id {
                    param
                } else {
                    param.map(|t| t.cast(self.dtype))
                }
            }
        }
        let mut mapper = AmpMapper {
            dtype,
            emb_id: self.id_emb.weight.id,
        };
        self.clone().map(&mut mapper)
    }

    #[inline]
    fn weight_float_dtype(&self) -> FloatDType {
        match self.global_fc.weight.val().dtype() {
            DType::F16 => FloatDType::F16,
            DType::BF16 => FloatDType::BF16,
            _ => FloatDType::F32,
        }
    }

    #[inline]
    fn embed_ids(&self, ids: Tensor<2, Int>, out_dtype: FloatDType) -> Tensor<3> {
        let emb = {
            #[cfg(any(feature = "metal", feature = "cuda", feature = "wgpu"))]
            {
                // Use `gather` on GPU backends so backward uses parallel atomic `scatter_add`
                // instead of Burn's 32-thread serial `select_assign` embedding backward kernel.
                let [bsz, seq] = ids.dims();
                let w = self.id_emb.weight.val();
                let d_emb = w.dims()[1];
                let idx_2d = ids.reshape([bsz * seq, 1]).repeat_dim(1, d_emb);
                w.gather(0, idx_2d).reshape([bsz, seq, d_emb])
            }
            #[cfg(not(any(feature = "metal", feature = "cuda", feature = "wgpu")))]
            {
                self.id_emb.forward(ids)
            }
        };
        if emb.dtype() != DType::from(out_dtype) {
            emb.cast(out_dtype)
        } else {
            emb
        }
    }

    /// Encode `[B, 1328]` + `[B, 80]` token IDs + `[B, 24]` char equip IDs into
    /// `(ctx [B, D], dec_tok [B, 20, D], hand_is_opp_target [B, 10, 1])`.
    fn encode_backbone_perceiver_io(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        decode_actions: bool,
    ) -> (Tensor<2>, Option<Tensor<3>>, Option<Tensor<3>>) {
        let w_dtype = self.weight_float_dtype();
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let use_fused_infer = pure_f16_infer || (pure_lowp_infer && cuda_fused_infer());
        let split_k = split_k_mode(pure_lowp_infer);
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

        let present = t_feat.clone().slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..1]); // [B, 64, 1]
        let ent_pad = present
            .reshape([bsz, 1, 1, NUM_ENTITY_TOKENS])
            .lower_elem(0.5);

        // Extract dual-bank target routing mask (`is_opp_target` at hand feature slot 14)
        let hand_is_opp_target = decode_actions.then(|| {
            t_feat.clone().slice([
                0..bsz,
                MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
                HAND_OPP_TARGET_FEAT_IDX..(HAND_OPP_TARGET_FEAT_IDX + 1),
            ]) // [B, 10, 1]
        });

        let g_ctx = silu(fast_rms_norm(
            linear_2d(&self.global_fc, g_feat, split_k),
            pure_f16_infer,
        )); // [B, D]
        let d = g_ctx.dims()[1];

        let max_tok_id = (self.id_emb.weight.dims()[0].saturating_sub(1)) as i64;
        let eq_present_3d = char_equip_ids
            .clone()
            .greater_elem(0)
            .float()
            .cast(w_dtype)
            .reshape([bsz, 6, 4]);
        let eq_present_4d = eq_present_3d.clone().unsqueeze_dim::<4>(3); // [B, 6, 4, 1]

        let (e_tok, pre_act_tok) = if !use_fused_infer && decode_actions {
            // Training path: slice untracked inputs before embedding/projection and `cat` bottom-up
            // so `burn-autodiff` never allocates full-size zero buffers for `e_tok` / `emb_all` slices.
            let tok_clamped = token_ids.clamp(0, max_tok_id);
            let eq_clamped = char_equip_ids.clamp(0, max_tok_id);
            let tok_0_6 = tok_clamped.clone().slice([0..bsz, 0..6]);
            let tok_6_20 = tok_clamped.clone().slice([0..bsz, 6..ACTION_DECODE_TOKENS]);
            let tok_20_64 = tok_clamped.slice([0..bsz, ACTION_DECODE_TOKENS..NUM_ENTITY_TOKENS]);

            let emb_0_6 = self.embed_ids(tok_0_6, w_dtype);
            let emb_6_20 = self.embed_ids(tok_6_20, w_dtype);
            let emb_20_64 = self.embed_ids(tok_20_64, w_dtype);
            let eq_vec = self.embed_ids(eq_clamped, w_dtype).reshape([bsz, 6, 4, 32]);

            let t_0_6 = t_feat.clone().slice([0..bsz, 0..6, 0..TOKEN_FEAT_DIM]);
            let t_6_20 = t_feat
                .clone()
                .slice([0..bsz, 6..ACTION_DECODE_TOKENS, 0..TOKEN_FEAT_DIM]);
            let t_20_64 = t_feat.slice([
                0..bsz,
                ACTION_DECODE_TOKENS..NUM_ENTITY_TOKENS,
                0..TOKEN_FEAT_DIM,
            ]);

            let raw_0_6 = silu(fast_rms_norm(
                linear_3d(
                    &self.token_fc,
                    Tensor::cat(vec![t_0_6, emb_0_6], 2),
                    split_k,
                ),
                false,
            ));
            let eq_sum = (eq_vec * eq_present_4d).sum_dim(2).reshape([bsz, 6, 32]);
            let slot_sum = eq_present_3d
                .reshape([bsz * 6, 4])
                .matmul(self.equip_slot_emb.weight.val())
                .reshape([bsz, 6, 32]);
            let char_eq_proj = linear_3d(&self.char_equip_fc, eq_sum + slot_sum, split_k); // [B, 6, D]
            let chars_fused = raw_0_6 + char_eq_proj;
            let act_rest = silu(fast_rms_norm(
                linear_3d(
                    &self.token_fc,
                    Tensor::cat(vec![t_6_20, emb_6_20], 2),
                    split_k,
                ),
                false,
            ));
            let act_tok = Tensor::cat(vec![chars_fused, act_rest], 1); // [B, 20, D]
            let non_act = silu(fast_rms_norm(
                linear_3d(
                    &self.token_fc,
                    Tensor::cat(vec![t_20_64, emb_20_64], 2),
                    split_k,
                ),
                false,
            ));
            let e_tok = Tensor::cat(vec![act_tok.clone(), non_act], 1); // [B, 64, D]
            (e_tok, Some(act_tok))
        } else {
            let ids_all = Tensor::cat(vec![token_ids, char_equip_ids], 1).clamp(0, max_tok_id);
            let emb_all = self.embed_ids(ids_all, w_dtype); // [B, 88, 32]
            let id_vec = emb_all.clone().slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..32]); // [B, 64, 32]
            let t_in = Tensor::cat(vec![t_feat, id_vec], 2); // [B, 64, 48]
            let e_tok_raw = silu(fast_rms_norm(
                linear_3d(&self.token_fc, t_in, split_k),
                pure_f16_infer,
            )); // [B, 64, D]

            // Fuse 24 character equipment IDs (`[B, 24]` -> `[B, 6, 4]`) with learned `equip_slot_emb [4, 32]`
            // directly into character tokens `[0..6]`: fused broadcast-sum in low-precision inference,
            // GEMM during training (zero outer-dim backward reduce!).
            let eq_vec = emb_all
                .slice([
                    0..bsz,
                    NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                    0..32,
                ])
                .reshape([bsz, 6, 4, 32]);
            let char_eq_sum = if use_fused_infer {
                let slot_vec = self.equip_slot_emb.weight.val().reshape([1, 1, 4, 32]);
                ((eq_vec + slot_vec) * eq_present_4d)
                    .sum_dim(2)
                    .reshape([bsz, 6, 32])
            } else {
                let eq_sum = (eq_vec * eq_present_4d).sum_dim(2).reshape([bsz, 6, 32]);
                let slot_sum = eq_present_3d
                    .reshape([bsz * 6, 4])
                    .matmul(self.equip_slot_emb.weight.val())
                    .reshape([bsz, 6, 32]);
                eq_sum + slot_sum
            };
            let char_eq_proj = linear_3d(&self.char_equip_fc, char_eq_sum, split_k); // [B, 6, D]
            let chars_fused = e_tok_raw.clone().slice([0..bsz, 0..6, 0..d]) + char_eq_proj;
            let rest_toks = e_tok_raw.slice([0..bsz, 6..NUM_ENTITY_TOKENS, 0..d]);
            let e_tok = Tensor::cat(vec![chars_fused, rest_toks], 1); // [B, 64, D]
            (e_tok, None)
        };

        // 1. Perceiver Cross-Encode: [B, M, D] queries <- [B, 64, D] keys/values (pre-swap QK-Norm!)
        // During CUDA Split-K training, expand `latent_queries` through `ones([g, 1]) @ base_q` so
        // backward reduces `bsz/g` rows across `g * M * D` parallel lanes instead of `G=2x1x1` (2 blocks).
        let lat0 = if split_k == SplitKMode::Train {
            let g = pick_split_k(bsz, split_k, 1, self.num_latents * d);
            if g > 1 {
                let ones = Tensor::<2>::ones([g, 1], &g_ctx.device()).cast(w_dtype);
                let base_g = ones
                    .matmul(
                        self.latent_queries
                            .weight
                            .val()
                            .reshape([1, self.num_latents * d]),
                    )
                    .reshape([g, 1, self.num_latents, d]);
                let g_ctx_4 = g_ctx.clone().reshape([g, bsz / g, 1, d]);
                (base_g + g_ctx_4).reshape([bsz, self.num_latents, d])
            } else {
                let base_q = self.latent_queries.weight.val().unsqueeze_dim::<3>(0); // [1, M, D]
                base_q + g_ctx.clone().unsqueeze_dim::<3>(1) // [B, M, D]
            }
        } else {
            let base_q = self.latent_queries.weight.val().unsqueeze_dim::<3>(0); // [1, M, D]
            base_q + g_ctx.clone().unsqueeze_dim::<3>(1) // [B, M, D]
        };

        let q_enc = fast_rms_norm(
            linear_3d(
                &self.cross_q,
                fast_rms_norm(lat0.clone(), pure_f16_infer),
                split_k,
            )
            .reshape([bsz, self.num_latents, self.n_heads, self.head_dim]),
            pure_f16_infer,
        )
        .swap_dims(1, 2); // [B, H, M, Dh]
        let enc_in = fast_rms_norm(e_tok.clone(), pure_f16_infer);
        let (k_enc_raw, v_enc_raw) = if use_fused_infer {
            let mut kv_enc = linear_3d(&self.cross_kv, enc_in, split_k).chunk(2, 2);
            let v = kv_enc.pop().unwrap();
            let k = kv_enc.pop().unwrap();
            (k, v)
        } else {
            linear_3d_split2(&self.cross_kv, enc_in, split_k)
        };
        let v_enc = v_enc_raw
            .reshape([bsz, NUM_ENTITY_TOKENS, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k_enc = fast_rms_norm(
            k_enc_raw.reshape([bsz, NUM_ENTITY_TOKENS, self.n_heads, self.head_dim]),
            pure_f16_infer,
        )
        .swap_dims(1, 2);

        let mask_val = if w_dtype == FloatDType::F16 {
            -1e4f32
        } else {
            -1e9f32
        };
        let enc_scores = q_enc
            .matmul(k_enc.swap_dims(2, 3))
            .mul_scalar(self.cross_scale)
            .mask_fill(ent_pad, mask_val);
        let enc_attn = safe_attn_softmax(enc_scores, w_dtype);
        let cross_out = enc_attn
            .matmul(v_enc)
            .swap_dims(1, 2)
            .reshape([bsz, self.num_latents, d]);
        let mut lat = lat0 + linear_3d(&self.cross_o, cross_out, split_k);

        // 2. L Latent Reasoning Blocks (`M x M`)
        for blk in &self.blocks {
            lat = blk.forward(lat, w_dtype, pure_f16_infer, pure_lowp_infer);
        }

        // 3. 1x Action-Only PerceiverIO Cross-Decode (`M -> 20` action entities)
        let dec_tok = decode_actions.then(|| {
            let act_tok =
                pre_act_tok.unwrap_or_else(|| e_tok.slice([0..bsz, 0..ACTION_DECODE_TOKENS, 0..d])); // [B, 20, D]
            let q_dec = fast_rms_norm(
                linear_3d(
                    &self.dec_q,
                    fast_rms_norm(act_tok.clone(), pure_f16_infer),
                    split_k,
                )
                .reshape([bsz, ACTION_DECODE_TOKENS, self.n_heads, self.head_dim]),
                pure_f16_infer,
            )
            .swap_dims(1, 2); // [B, H, 20, Dh]
            let dec_in = fast_rms_norm(lat.clone(), pure_f16_infer);
            let (k_dec_raw, v_dec_raw) = if use_fused_infer {
                let mut kv_dec = linear_3d(&self.dec_kv, dec_in, split_k).chunk(2, 2);
                let v = kv_dec.pop().unwrap();
                let k = kv_dec.pop().unwrap();
                (k, v)
            } else {
                linear_3d_split2(&self.dec_kv, dec_in, split_k)
            };
            let v_dec = v_dec_raw
                .reshape([bsz, self.num_latents, self.n_heads, self.head_dim])
                .swap_dims(1, 2);
            let k_dec = fast_rms_norm(
                k_dec_raw.reshape([bsz, self.num_latents, self.n_heads, self.head_dim]),
                pure_f16_infer,
            )
            .swap_dims(1, 2);

            let dec_scores = q_dec
                .matmul(k_dec.swap_dims(2, 3))
                .mul_scalar(self.cross_scale);
            let dec_attn = safe_attn_softmax(dec_scores, w_dtype);
            let dec_out =
                dec_attn
                    .matmul(v_dec)
                    .swap_dims(1, 2)
                    .reshape([bsz, ACTION_DECODE_TOKENS, d]);
            act_tok + linear_3d(&self.dec_o, dec_out, split_k) // [B, 20, D]
        });

        // 4. Pooled global+latent context `[B, D]`
        let lat_mean = lat.mean_dim(1).reshape([bsz, d]);
        let ctx = silu(fast_rms_norm(
            linear_2d(&self.ctx_fc, Tensor::cat(vec![g_ctx, lat_mean], 1), split_k),
            pure_f16_infer,
        ));
        (ctx, dec_tok, hand_is_opp_target)
    }

    #[inline]
    fn policy_from_decoded(
        &self,
        ctx: Tensor<2>,
        dec_tok: Tensor<3>,
        hand_is_opp_target: Tensor<3>,
        action_mask: Tensor<2>,
    ) -> Tensor<2> {
        let [bsz, d] = ctx.dims();
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let ctx_3 = ctx.clone().unsqueeze_dim::<3>(1); // [B, 1, D]

        let dec_act = silu(dec_tok + ctx_3); // [B, 20, D]
        let my_chars = dec_act.clone().slice([
            0..bsz,
            MY_CHARS_TOK_START..(MY_CHARS_TOK_START + MY_CHARS_LEN),
            0..d,
        ]); // [B, 3, D]
        let opp_chars = dec_act.clone().slice([
            0..bsz,
            OPP_CHARS_TOK_START..(OPP_CHARS_TOK_START + OPP_CHARS_LEN),
            0..d,
        ]); // [B, 3, D]
        let my_hands = dec_act.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            0..d,
        ]); // [B, 10, D]
        let active_skills = dec_act.slice([
            0..bsz,
            ACTIVE_SKILLS_TOK_START..(ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_LEN),
            0..d,
        ]); // [B, 4, D]

        // [0..3]: Switch(0..3)
        let sw_logits =
            linear_3d(&self.ptr_switch, my_chars.clone(), split_k).reshape([bsz, MY_CHARS_LEN]);

        // [3..7]: Active-Skill-Embedding Pointer (`ptr_skill`)
        let skill_logits =
            linear_3d(&self.ptr_skill, active_skills, split_k).reshape([bsz, ACTIVE_SKILLS_LEN]);

        // [7..47] + [47..57]: CMMA-aligned `ptr_card_q` (`32`) + fused `ptr_hand_scalars` (`[play_notarget, tune]`)
        let hand_scalars = linear_3d(&self.ptr_hand_scalars, my_hands.clone(), split_k); // [B, 10, 2]
        let play_notarget = hand_scalars.clone().slice([0..bsz, 0..MY_HANDS_LEN, 0..1]); // [B, 10, 1]
        let tune_logits = hand_scalars
            .slice([0..bsz, 0..MY_HANDS_LEN, 1..2])
            .reshape([bsz, MY_HANDS_LEN]); // [B, 10]
        let q_h = linear_3d(&self.ptr_card_q, my_hands, split_k); // [B, 10, 32]
        let k_my = linear_3d(&self.ptr_my_k, my_chars, split_k); // [B, 3, 32]
        let k_opp = linear_3d(&self.ptr_opp_k, opp_chars, split_k); // [B, 3, 32]
        let scores_my = q_h
            .clone()
            .matmul(k_my.swap_dims(1, 2))
            .mul_scalar(self.ptr_scale); // [B, 10, 3]
        let scores_opp = q_h.matmul(k_opp.swap_dims(1, 2)).mul_scalar(self.ptr_scale); // [B, 10, 3]
        let keep_my = hand_is_opp_target.clone().neg().add_scalar(1.0f32);
        let target_scores = scores_my * keep_my + scores_opp * hand_is_opp_target; // [B, 10, 3]
        let play_logits =
            Tensor::cat(vec![play_notarget, target_scores], 2).reshape([bsz, MY_HANDS_LEN * 4]); // [B, 40]

        // [57..110]: DeclareEnd + Mulligan(32) + Reroll(14) + SelectChoice(5) + Technique(1) (53)
        let meta_logits = linear_2d(&self.head_meta, ctx, split_k);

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
    fn public_value_from_ctx(&self, ctx: Tensor<2>) -> Tensor<1> {
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let h = silu(fast_rms_norm(
            linear_2d(&self.pub_val_fc1, ctx, split_k),
            pure_f16_infer,
        ));
        let v = linear_2d(&self.pub_val_fc2, h, split_k).squeeze_dim::<1>(1);
        if v.dtype() != DType::F32 {
            v.cast(FloatDType::F32)
        } else {
            v
        }
    }

    #[inline]
    fn belief_from_ctx(&self, ctx: Tensor<2>) -> Tensor<2> {
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let h = silu(linear_2d(&self.belief_fc1, ctx, split_k));
        let out = linear_2d(&self.belief_fc2, h, split_k);
        if out.dtype() != DType::F32 {
            out.cast(FloatDType::F32)
        } else {
            out
        }
    }

    #[inline]
    fn oracle_value_from_ctx_and_priv(&self, ctx: Tensor<2>, priv_vec: Tensor<2>) -> Tensor<1> {
        let w_dtype = self.weight_float_dtype();
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let priv_vec = if priv_vec.dtype() != DType::from(w_dtype) {
            priv_vec.cast(w_dtype)
        } else {
            priv_vec
        };
        let critic_in = Tensor::cat(vec![ctx, priv_vec], 1);
        let v_h = silu(fast_rms_norm(
            linear_2d(&self.critic_fc1, critic_in, split_k),
            pure_f16_infer,
        ));
        let v = linear_2d(&self.critic_fc2, v_h, split_k).squeeze_dim::<1>(1);
        if v.dtype() != DType::F32 {
            v.cast(FloatDType::F32)
        } else {
            v
        }
    }

    /// Rollout-only forward pass `(log_probs [B, A], v_oracle [B])` — skips belief & v_pub heads!
    pub fn forward_rollout(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (ctx, dec_tok, opp_tgt) =
            self.encode_backbone_perceiver_io(actor_obs, token_ids, char_equip_ids, true);
        let log_probs =
            self.policy_from_decoded(ctx.clone(), dec_tok.unwrap(), opp_tgt.unwrap(), action_mask);
        let values = self.oracle_value_from_ctx_and_priv(ctx, critic_priv);
        (log_probs, values)
    }

    /// Masked policy log-probabilities `[B, ACTION_SPACE_SIZE]` and pooled context.
    pub fn forward_policy(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let (ctx, dec_tok, opp_tgt) =
            self.encode_backbone_perceiver_io(actor_obs, token_ids, char_equip_ids, true);
        let log_probs =
            self.policy_from_decoded(ctx.clone(), dec_tok.unwrap(), opp_tgt.unwrap(), action_mask);
        (log_probs, ctx)
    }

    /// Oracle value-only forward pass `[B]` for GAE bootstrap.
    pub fn forward_value(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
    ) -> Tensor<1> {
        let (ctx, _, _) =
            self.encode_backbone_perceiver_io(actor_obs, token_ids, char_equip_ids, false);
        self.oracle_value_from_ctx_and_priv(ctx, critic_priv)
    }

    /// Zero-covariate-shift test-time search forward pass `(log_probs [B, A], v_pub [B])`
    /// using the decoupled Public Value Head `V_pub(ctx)` directly!
    pub fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (ctx, dec_tok, opp_tgt) =
            self.encode_backbone_perceiver_io(actor_obs, token_ids, char_equip_ids, true);
        let log_probs =
            self.policy_from_decoded(ctx.clone(), dec_tok.unwrap(), opp_tgt.unwrap(), action_mask);
        let v_pub = self.public_value_from_ctx(ctx);
        (log_probs, v_pub)
    }

    /// Root SO-ISMCTS forward pass returning `(log_probs [B, A], v_pub [B], belief [B, 64])`
    /// in a single backbone pass (for belief-sampled dice + threat-weighted determinization).
    pub fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let (ctx, dec_tok, opp_tgt) =
            self.encode_backbone_perceiver_io(actor_obs, token_ids, char_equip_ids, true);
        let log_probs =
            self.policy_from_decoded(ctx.clone(), dec_tok.unwrap(), opp_tgt.unwrap(), action_mask);
        let v_pub = self.public_value_from_ctx(ctx.clone());
        let belief = self.belief_from_ctx(ctx);
        (log_probs, v_pub, belief)
    }

    /// Full training forward pass returning
    /// `(log_probs [B, A], v_oracle [B], v_pub [B], belief_pred [B, 64])`.
    pub fn forward_all(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>, Tensor<2>) {
        let (ctx, dec_tok, opp_tgt) =
            self.encode_backbone_perceiver_io(actor_obs, token_ids, char_equip_ids, true);
        let log_probs =
            self.policy_from_decoded(ctx.clone(), dec_tok.unwrap(), opp_tgt.unwrap(), action_mask);
        let v_oracle = self.oracle_value_from_ctx_and_priv(ctx.clone(), critic_priv);
        let v_pub = self.public_value_from_ctx(ctx.clone());
        let belief = self.belief_from_ctx(ctx);
        (log_probs, v_oracle, v_pub, belief)
    }
}
