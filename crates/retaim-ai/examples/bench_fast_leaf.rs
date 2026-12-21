// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Standalone Burn 0.22 forward-only inference micro-benchmark comparing:
//   1. v5.0 Baseline (`Core-32 + Context-64`, `d=384, h=6, L=6`: `6S + 2C + 6F`, `d_ff=2d=768` ReLU²)
//   2. v6.0-final Alt-A1-Fixed + H3 + Qwen Gate (`L0[C+S+F] -> L1[F] -> L2[S+F] -> L3[C+F] -> L4[F] -> L5[S+F]`,
//      `d_ff=3d=1152` ReLU², reused-KV `[9]x32` ptr cross-attn, per-head post-SDPA sigmoid gate,
//      `GLOBAL_FEAT_DIM=132`, `H3` 3-block `ResReLU²(384->768->384)`)
//   3. v6.0 Distilled Fast Leaf (DeepSets + SharedHand `W=512 L=4 2xFF`, zero attention)
//
// Usage:
//   cargo run --release -p retaim-ai --no-default-features --features metal --example bench_fast_leaf -- \
//     --precision f16 --iters 40 --warmup 8 --batches 1,8,16,32

use std::env;
use std::hint::black_box;
use std::time::Instant;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{
    DType, FloatDType,
    activation::{log_softmax, relu, sigmoid, silu, softmax},
};
use retaim_core::action::{ACTION_SPACE_SIZE, NUM_REROLL_PRESETS, PLAY_TARGETS_PER_CARD};
use retaim_core::encoder::{
    ACTIVE_SKILLS_TOK_START, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS, DENSE_VOCAB_SIZE,
    GLOBAL_CLS_TOK_IDX, GLOBAL_FEAT_DIM, HAND_BANK_FEAT_END, HAND_BANK_FEAT_START,
    MY_CHARS_TOK_START, MY_HANDS_TOK_START, MY_SUMMONS_TOK_START, MY_SUPPORTS_TOK_START,
    NUM_ENTITY_TOKENS, OPP_CHARS_TOK_START, OPP_DECK_TOK_IDX, OPP_SUMMONS_TOK_START,
    SELECT_CANDS_TOK_START, STATIC_SEM_DIM, TOKEN_FEAT_DIM, VOCAB_SIZE, build_dense_to_vocab_lut,
    build_static_sem_table,
};

const D_MODEL: usize = 384;
const N_HEADS: usize = 6;
const HEAD_DIM: usize = D_MODEL / N_HEADS; // 64
const V5_LAYERS: usize = 6;
const V5_D_FF: usize = D_MODEL * 2; // 768
const V6_D_FF: usize = D_MODEL * 3; // 1152
const V5_GLOBAL_FEAT_DIM: usize = 64;
const V6_GLOBAL_FEAT_DIM: usize = GLOBAL_FEAT_DIM; // 132
const H3_BLOCKS: usize = 3;
const H3_D_FF: usize = D_MODEL * 2; // 768

const FAST_LEAF_ENT_DIM: usize = 256;
const FAST_LEAF_WIDTH: usize = 512;
const FAST_LEAF_D_FF: usize = FAST_LEAF_WIDTH * 2; // 1024
const FAST_LEAF_BLOCKS: usize = 4;

const MY_CHARS_LEN: usize = 3;
const OPP_CHARS_LEN: usize = 3;
const TOTAL_CHARS_LEN: usize = MY_CHARS_LEN + OPP_CHARS_LEN;
const MY_HANDS_LEN: usize = 10;
const MULLIGAN_HAND_LEN: usize = 5;
const MULLIGAN_MASKS_LEN: usize = 32;
const INNATE_SKILLS_LEN: usize = 4;
const ACTIVE_SKILLS_ALL_LEN: usize = 5;
const MY_SUPPORTS_LEN: usize = 4;
const MY_SUMMONS_LEN: usize = 4;
const OPP_SUMMONS_LEN: usize = 4;
const SELECT_CANDS_LEN: usize = 5;
const PTR_CTX_LEN: usize = SELECT_CANDS_LEN + MY_SUMMONS_LEN; // 9
const EMB_DIM: usize = 32;
const TOKEN_IN_DIM: usize = TOKEN_FEAT_DIM + EMB_DIM + STATIC_SEM_DIM; // 120
const PTR_DIM: usize = 32;
const PTR_BANKS: usize = HAND_BANK_FEAT_END - HAND_BANK_FEAT_START; // 5
const PTR_TARGET_SLOTS: usize = PLAY_TARGETS_PER_CARD - 1; // 4
const HEAD_META_DIM: usize = 1 + 1 + NUM_REROLL_PRESETS + SELECT_CANDS_LEN; // 23

const SELECT_CANDS_CTX_START: usize = SELECT_CANDS_TOK_START - CORE_TOKENS; // 0
const MY_SUMMONS_CTX_START: usize = MY_SUMMONS_TOK_START - CORE_TOKENS; // 5

const _: () = assert!(HEAD_DIM * N_HEADS == D_MODEL);
const _: () = assert!(HEAD_DIM == 64);
const _: () = assert!(SELECT_CANDS_CTX_START == 0);
const _: () = assert!(MY_SUMMONS_CTX_START == SELECT_CANDS_LEN);
const _: () = assert!(PTR_CTX_LEN == 9);
const _: () = assert!(TOKEN_IN_DIM == 120);
const _: () = assert!(PTR_BANKS == 5);
const _: () = assert!(PTR_TARGET_SLOTS == 4);
const _: () = assert!(HEAD_META_DIM == 23);
const _: () = assert!(
    MY_CHARS_LEN
        + INNATE_SKILLS_LEN
        + MY_HANDS_LEN * PLAY_TARGETS_PER_CARD
        + MY_HANDS_LEN
        + 1
        + MULLIGAN_MASKS_LEN
        + NUM_REROLL_PRESETS
        + SELECT_CANDS_LEN
        + 1
        == ACTION_SPACE_SIZE
);

// ---------------------------------------------------------------------------
// Backend & CLI helpers
// ---------------------------------------------------------------------------

fn backend_name() -> &'static str {
    if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "wgpu") {
        "wgpu"
    } else if cfg!(feature = "amx") {
        "amx"
    } else if cfg!(feature = "flex") {
        "flex"
    } else {
        "default"
    }
}

fn default_infer_dtype() -> FloatDType {
    if cfg!(feature = "cuda") {
        FloatDType::BF16
    } else if cfg!(feature = "metal") {
        FloatDType::F16
    } else {
        FloatDType::F32
    }
}

fn parse_precision(spec: &str) -> FloatDType {
    match spec.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "half" => FloatDType::F16,
        "bf16" | "bfloat16" => FloatDType::BF16,
        "f32" | "fp32" | "float" => FloatDType::F32,
        other => panic!("invalid --precision `{other}` (expected f16|bf16|f32)"),
    }
}

fn dtype_name(dt: FloatDType) -> &'static str {
    match dt {
        FloatDType::F16 => "f16",
        FloatDType::BF16 => "bf16",
        FloatDType::F32 => "f32",
        _ => "other",
    }
}

fn init_optimal_device() -> Device {
    #[cfg(feature = "metal")]
    {
        Device::wgpu_options()
            .graphics_api(burn::tensor::wgpu::WgpuBackend::Metal)
            .memory_config(burn::tensor::wgpu::MemoryConfiguration::Adaptive)
            .tasks_max(128)
            .init()
            .unwrap_or_else(|_| Device::default())
    }
    #[cfg(not(feature = "metal"))]
    {
        Device::default()
    }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_batches(raw: &str) -> Vec<usize> {
    let batches: Vec<usize> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let b = s
                .parse::<usize>()
                .unwrap_or_else(|e| panic!("invalid batch size `{s}` in --batches: {e}"));
            assert!(b > 0, "batch size must be > 0 in --batches");
            b
        })
        .collect();
    assert!(
        !batches.is_empty(),
        "--batches must contain at least one batch size"
    );
    batches
}

fn format_commas(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Module parameter counting & float casting
// ---------------------------------------------------------------------------

fn count_params<M: Module>(m: &M) -> usize {
    struct Counter(usize);
    impl ModuleVisitor for Counter {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0 += param.val().shape().num_elements();
        }
    }
    let mut c = Counter(0);
    m.visit(&mut c);
    c.0
}

fn map_float_params<M: Module>(m: M, dtype: FloatDType) -> M {
    struct CastMapper(FloatDType);
    impl ModuleMapper for CastMapper {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            param.map(|t| t.cast(self.0))
        }
    }
    let mut mapper = CastMapper(dtype);
    m.map(&mut mapper)
}

// ---------------------------------------------------------------------------
// Tensor & math helpers (matching crates/retaim-ai/src/model.rs)
// ---------------------------------------------------------------------------

#[inline]
fn cast_f32<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    if t.dtype() != DType::F32 {
        t.cast(FloatDType::F32)
    } else {
        t
    }
}

#[inline]
fn ensure_dtype<const D: usize>(t: Tensor<D>, dtype: FloatDType) -> Tensor<D> {
    if t.dtype() != DType::from(dtype) {
        t.cast(dtype)
    } else {
        t
    }
}

#[inline]
fn linear_2d(lin: &Linear, x: Tensor<2>) -> Tensor<2> {
    lin.forward(x)
}

#[inline]
fn linear_3d(lin: &Linear, x: Tensor<3>) -> Tensor<3> {
    let [b, s, d_in] = x.dims();
    let d_out = lin.weight.dims()[1];
    lin.forward(x.reshape([b * s, d_in])).reshape([b, s, d_out])
}

#[inline]
fn fast_rms_inv<const D: usize>(x: &Tensor<D>, pure_f16_infer: bool) -> Tensor<D> {
    if x.dtype() == DType::F16 && pure_f16_infer {
        let mean_sq_scaled = x.clone().mul_scalar(0.25f32).square().mean_dim(D - 1);
        (mean_sq_scaled.cast(FloatDType::F32).mul_scalar(16.0f32) + 1e-5f32)
            .sqrt()
            .recip()
            .cast(FloatDType::F16)
    } else {
        let mean_sq = x.clone().square().mean_dim(D - 1);
        (mean_sq + 1e-5f32).sqrt().recip()
    }
}

#[inline]
fn fast_rms_norm<const D: usize>(x: Tensor<D>, pure_f16_infer: bool) -> Tensor<D> {
    let inv_rms = fast_rms_inv(&x, pure_f16_infer);
    x * inv_rms
}

#[inline]
fn fast_rms_norm_swap12(x: Tensor<4>, pure_f16_infer: bool) -> Tensor<4> {
    let inv_rms = fast_rms_inv(&x, pure_f16_infer);
    x.swap_dims(1, 2) * inv_rms.swap_dims(1, 2)
}

#[inline]
fn safe_attn_softmax(scores: Tensor<4>, w_dtype: FloatDType) -> Tensor<4> {
    if w_dtype == FloatDType::F16 {
        softmax(scores.cast(FloatDType::F32), 3).cast(FloatDType::F16)
    } else {
        softmax(scores, 3)
    }
}

#[inline]
fn fused_5bank_pointer_scores(
    q_card: Tensor<3>,
    k_banks: [Tensor<3>; PTR_BANKS],
    hand_bank_oh: Tensor<3>,
    ptr_scale: f32,
    w_dtype: FloatDType,
) -> Tensor<3> {
    let [k_my_char, k_opp_char, k_my_supp, k_my_summ, k_opp_summ] = k_banks;
    let [bsz, n_cards, _] = q_card.dims();
    let zeros_1 = Tensor::<3>::zeros([bsz, 1, PTR_DIM], &q_card.device()).cast(w_dtype);
    let k_all = Tensor::cat(
        vec![
            k_my_char,
            zeros_1.clone(),
            k_opp_char,
            zeros_1,
            k_my_supp,
            k_my_summ,
            k_opp_summ,
        ],
        1,
    ); // [B, 20, 32]
    let all_scores = q_card.matmul(k_all.swap_dims(1, 2)).mul_scalar(ptr_scale); // [B, 10, 20]
    (all_scores.reshape([bsz, n_cards, PTR_BANKS, PTR_TARGET_SLOTS])
        * hand_bank_oh.unsqueeze_dim::<4>(3))
    .sum_dim(2)
    .reshape([bsz, n_cards, PTR_TARGET_SLOTS])
}

#[inline]
fn remap_dense_ids(dense_to_vocab: &Tensor<1, Int>, dense_ids: Tensor<2, Int>) -> Tensor<2, Int> {
    let [bsz, seq] = dense_ids.dims();
    let max_dense = (dense_to_vocab.dims()[0].saturating_sub(1)) as i64;
    let flat = dense_ids.clamp(0, max_dense).reshape([bsz * seq]);
    dense_to_vocab.clone().select(0, flat).reshape([bsz, seq])
}

#[inline]
fn lookup_static_sem(
    static_sem: &Tensor<2>,
    vocab_ids: Tensor<2, Int>,
    out_dtype: FloatDType,
) -> Tensor<3> {
    let [bsz, seq] = vocab_ids.dims();
    let max_sem_id = (static_sem.dims()[0].saturating_sub(1)) as i64;
    let flat = vocab_ids.reshape([bsz * seq]);
    let flat = if max_sem_id < (VOCAB_SIZE - 1) as i64 {
        flat.clamp(0, max_sem_id)
    } else {
        flat
    };
    let sem = static_sem
        .clone()
        .select(0, flat)
        .reshape([bsz, seq, STATIC_SEM_DIM]);
    ensure_dtype(sem, out_dtype)
}

#[inline]
fn embed_ids(id_emb: &Embedding, ids: Tensor<2, Int>, out_dtype: FloatDType) -> Tensor<3> {
    let max_id = (id_emb.weight.dims()[0].saturating_sub(1)) as i64;
    let ids = if max_id < (VOCAB_SIZE - 1) as i64 {
        ids.clamp(0, max_id)
    } else {
        ids
    };
    ensure_dtype(id_emb.forward(ids), out_dtype)
}

fn build_mulligan_bits(device: &Device) -> Tensor<2> {
    let mut mull_bits = [0.0f32; MULLIGAN_HAND_LEN * MULLIGAN_MASKS_LEN];
    for i in 0..MULLIGAN_HAND_LEN {
        for m in 0..MULLIGAN_MASKS_LEN {
            mull_bits[i * MULLIGAN_MASKS_LEN + m] = if ((m >> i) & 1) != 0 { 1.0 } else { 0.0 };
        }
    }
    Tensor::<1>::from_data(mull_bits.as_slice(), device)
        .reshape([MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN])
}

// ---------------------------------------------------------------------------
// Shared Core-32 + Context-64 Stem & Policy / p_win Head
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct TransformerStem {
    dense_to_vocab: Tensor<1, Int>,
    static_sem: Tensor<2>,
    id_emb: Embedding,
    equip_slot_emb: Embedding,
    char_equip_fc: Linear,
    global_fc: Linear,
    token_fc: Linear,
    core_pos_emb: Embedding,
    ctx_pos_emb: Embedding,
    cross_kv: Linear,
}

struct StemOut {
    core: Tensor<3>,
    ctx_tok: Tensor<3>,
    k_ctx_t: Tensor<4>,
    v_ctx: Tensor<4>,
    ctx_bias: Tensor<4>,
    g_proj: Tensor<2>,
    hand_bank_oh: Tensor<3>,
}

struct CtxKv<'a> {
    k_t: &'a Tensor<4>,
    v: &'a Tensor<4>,
    bias: &'a Tensor<4>,
}

struct PolicyInputs {
    ctx: Tensor<2>,
    my_summons: Tensor<3>,
    select_cands: Tensor<3>,
    hand_bank_oh: Tensor<3>,
    action_mask: Tensor<2>,
}

impl TransformerStem {
    fn new(global_dim: usize, device: &Device) -> Self {
        let dense_lut = build_dense_to_vocab_lut();
        let dense_to_vocab = Tensor::<1, Int>::from_data(dense_lut.as_slice(), device);
        let sem_table = build_static_sem_table();
        let static_sem = Tensor::<1>::from_data(sem_table.as_slice(), device)
            .reshape([VOCAB_SIZE, STATIC_SEM_DIM]);
        Self {
            dense_to_vocab,
            static_sem,
            id_emb: EmbeddingConfig::new(VOCAB_SIZE, EMB_DIM).init(device),
            equip_slot_emb: EmbeddingConfig::new(4, EMB_DIM).init(device),
            char_equip_fc: LinearConfig::new(EMB_DIM, D_MODEL)
                .with_bias(false)
                .init(device),
            global_fc: LinearConfig::new(global_dim, D_MODEL).init(device),
            token_fc: LinearConfig::new(TOKEN_IN_DIM, D_MODEL)
                .with_bias(false)
                .init(device),
            core_pos_emb: EmbeddingConfig::new(CORE_TOKENS, D_MODEL).init(device),
            ctx_pos_emb: EmbeddingConfig::new(CONTEXT_TOKENS, D_MODEL).init(device),
            cross_kv: LinearConfig::new(D_MODEL, D_MODEL * 2)
                .with_bias(false)
                .init(device),
        }
    }

    fn cast_buffers(&mut self, dtype: FloatDType) {
        if self.static_sem.dtype() != DType::from(dtype) {
            self.static_sem = self.static_sem.clone().cast(dtype);
        }
    }

    fn encode(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        global_dim: usize,
        w_dtype: FloatDType,
    ) -> StemOut {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let actor_obs = ensure_dtype(actor_obs, w_dtype);
        let [bsz, _] = actor_obs.dims();
        let g_feat = actor_obs.clone().slice([0..bsz, 0..global_dim]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                global_dim..(global_dim + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        let mask_scale = if w_dtype == FloatDType::F16 {
            1e4f32
        } else {
            1e9f32
        };
        let ctx_present = t_feat
            .clone()
            .slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..1]);
        let ctx_bias = ctx_present
            .lower_elem(0.5)
            .float()
            .cast(w_dtype)
            .mul_scalar(-mask_scale)
            .reshape([bsz, 1, 1, CONTEXT_TOKENS]);

        let hand_bank_oh = t_feat.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            HAND_BANK_FEAT_START..HAND_BANK_FEAT_END,
        ]);

        let g_proj = silu(fast_rms_norm(
            linear_2d(&self.global_fc, g_feat),
            pure_f16_infer,
        ));

        let eq_present_4d = char_equip_ids
            .clone()
            .greater_elem(0)
            .float()
            .cast(w_dtype)
            .reshape([bsz, TOTAL_CHARS_LEN, 4])
            .unsqueeze_dim::<4>(3);

        let ids_all = Tensor::cat(vec![token_ids, char_equip_ids], 1);
        let mapped_all = remap_dense_ids(&self.dense_to_vocab, ids_all);
        let tok_mapped = mapped_all.clone().slice([0..bsz, 0..NUM_ENTITY_TOKENS]);
        let emb_all = embed_ids(&self.id_emb, mapped_all, w_dtype);
        let id_vec = emb_all
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..EMB_DIM]);
        let sem_vec = lookup_static_sem(&self.static_sem, tok_mapped, w_dtype);
        let t_in = Tensor::cat(vec![t_feat, id_vec, sem_vec], 2);
        let e_tok_raw = silu(fast_rms_norm(
            linear_3d(&self.token_fc, t_in),
            pure_f16_infer,
        ));

        let eq_vec = emb_all
            .slice([
                0..bsz,
                NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                0..EMB_DIM,
            ])
            .reshape([bsz, TOTAL_CHARS_LEN, 4, EMB_DIM]);
        let slot_vec = self.equip_slot_emb.weight.val().reshape([1, 1, 4, EMB_DIM]);
        let char_eq_sum = ((eq_vec + slot_vec) * eq_present_4d).sum_dim(2).reshape([
            bsz,
            TOTAL_CHARS_LEN,
            EMB_DIM,
        ]);
        let char_eq_proj = linear_3d(&self.char_equip_fc, char_eq_sum);

        let chars_fused = e_tok_raw
            .clone()
            .slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..D_MODEL])
            + char_eq_proj;
        let core_rest = e_tok_raw
            .clone()
            .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS, 0..D_MODEL]);
        let core_raw = Tensor::cat(vec![chars_fused, core_rest], 1);
        let ctx_tok_raw = e_tok_raw.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..D_MODEL]);

        let core = core_raw
            + self.core_pos_emb.weight.val().unsqueeze_dim::<3>(0)
            + g_proj.clone().unsqueeze_dim::<3>(1);
        let ctx_tok = ctx_tok_raw + self.ctx_pos_emb.weight.val().unsqueeze_dim::<3>(0);

        let ctx_tok_norm = fast_rms_norm(ctx_tok.clone(), pure_f16_infer);
        let mut kv_parts = linear_3d(&self.cross_kv, ctx_tok_norm).chunk(2, 2);
        let vc_raw = kv_parts.pop().unwrap();
        let kc_raw = kv_parts.pop().unwrap();
        let v_ctx = vc_raw
            .reshape([bsz, CONTEXT_TOKENS, N_HEADS, HEAD_DIM])
            .swap_dims(1, 2);
        let k_ctx_t = fast_rms_norm_swap12(
            kc_raw.reshape([bsz, CONTEXT_TOKENS, N_HEADS, HEAD_DIM]),
            pure_f16_infer,
        )
        .swap_dims(2, 3);

        StemOut {
            core,
            ctx_tok,
            k_ctx_t,
            v_ctx,
            ctx_bias,
            g_proj,
            hand_bank_oh,
        }
    }
}

#[derive(Module, Debug)]
struct PolicyAndPwinHead {
    mulligan_bits: Tensor<2>,
    ptr_switch: Linear,
    ptr_skill: Linear,
    ptr_card_q: Linear,
    ptr_hand_scalars: Linear,
    ptr_my_char_k: Linear,
    ptr_opp_char_k: Linear,
    ptr_my_supp_k: Linear,
    ptr_my_summ_k: Linear,
    ptr_opp_summ_k: Linear,
    ptr_mulligan: Linear,
    ptr_select_q: Linear,
    ptr_select_k: Linear,
    head_meta: Linear,
    pwin_fc1: Linear,
    pwin_fc2: Linear,
    ptr_scale: f32,
}

impl PolicyAndPwinHead {
    fn new(device: &Device) -> Self {
        let d_pwin = D_MODEL / 2; // 192
        Self {
            mulligan_bits: build_mulligan_bits(device),
            ptr_switch: LinearConfig::new(D_MODEL, 1).with_bias(false).init(device),
            ptr_skill: LinearConfig::new(D_MODEL, 1).with_bias(false).init(device),
            ptr_card_q: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_hand_scalars: LinearConfig::new(D_MODEL, 2).with_bias(false).init(device),
            ptr_my_char_k: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_opp_char_k: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_my_supp_k: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_my_summ_k: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_opp_summ_k: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_mulligan: LinearConfig::new(D_MODEL, 1).with_bias(false).init(device),
            ptr_select_q: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            ptr_select_k: LinearConfig::new(D_MODEL, PTR_DIM)
                .with_bias(false)
                .init(device),
            head_meta: LinearConfig::new(D_MODEL, HEAD_META_DIM).init(device),
            pwin_fc1: LinearConfig::new(D_MODEL, d_pwin).init(device),
            pwin_fc2: LinearConfig::new(d_pwin, 1).init(device),
            ptr_scale: (PTR_DIM as f32).sqrt().recip(),
        }
    }

    fn cast_buffers(&mut self, dtype: FloatDType) {
        if self.mulligan_bits.dtype() != DType::from(dtype) {
            self.mulligan_bits = self.mulligan_bits.clone().cast(dtype);
        }
    }

    fn forward(
        &self,
        core_out: &Tensor<3>,
        inp: PolicyInputs,
        w_dtype: FloatDType,
    ) -> (Tensor<2>, Tensor<1>) {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let PolicyInputs {
            ctx,
            my_summons,
            select_cands,
            hand_bank_oh,
            action_mask,
        } = inp;
        let [bsz, _] = ctx.dims();

        let my_chars = core_out.clone().slice([
            0..bsz,
            MY_CHARS_TOK_START..(MY_CHARS_TOK_START + MY_CHARS_LEN),
            0..D_MODEL,
        ]);
        let opp_chars = core_out.clone().slice([
            0..bsz,
            OPP_CHARS_TOK_START..(OPP_CHARS_TOK_START + OPP_CHARS_LEN),
            0..D_MODEL,
        ]);
        let my_hands = core_out.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            0..D_MODEL,
        ]);
        let active_skills_all = core_out.clone().slice([
            0..bsz,
            ACTIVE_SKILLS_TOK_START..(ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN),
            0..D_MODEL,
        ]);
        let my_supports = core_out.clone().slice([
            0..bsz,
            MY_SUPPORTS_TOK_START..(MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN),
            0..D_MODEL,
        ]);
        let opp_summons = core_out.clone().slice([
            0..bsz,
            OPP_SUMMONS_TOK_START..(OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN),
            0..D_MODEL,
        ]);

        let sw_logits = linear_3d(&self.ptr_switch, my_chars.clone()).reshape([bsz, MY_CHARS_LEN]);
        let skill_all =
            linear_3d(&self.ptr_skill, active_skills_all).reshape([bsz, ACTIVE_SKILLS_ALL_LEN]);
        let skill_logits = skill_all.clone().slice([0..bsz, 0..INNATE_SKILLS_LEN]);
        let tech_logit = skill_all.slice([0..bsz, INNATE_SKILLS_LEN..ACTIVE_SKILLS_ALL_LEN]);

        let hand_scalars = linear_3d(&self.ptr_hand_scalars, my_hands.clone());
        let play_notarget = hand_scalars.clone().slice([0..bsz, 0..MY_HANDS_LEN, 0..1]);
        let tune_logits = hand_scalars
            .slice([0..bsz, 0..MY_HANDS_LEN, 1..2])
            .reshape([bsz, MY_HANDS_LEN]);

        let q_card = linear_3d(&self.ptr_card_q, my_hands.clone());
        let target_scores = fused_5bank_pointer_scores(
            q_card,
            [
                linear_3d(&self.ptr_my_char_k, my_chars),
                linear_3d(&self.ptr_opp_char_k, opp_chars),
                linear_3d(&self.ptr_my_supp_k, my_supports),
                linear_3d(&self.ptr_my_summ_k, my_summons),
                linear_3d(&self.ptr_opp_summ_k, opp_summons),
            ],
            hand_bank_oh,
            self.ptr_scale,
            w_dtype,
        );
        let play_logits = Tensor::cat(vec![play_notarget, target_scores], 2)
            .reshape([bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD]);

        let head_meta = linear_2d(&self.head_meta, ctx.clone());
        let declare_end_logit = head_meta.clone().slice([0..bsz, 0..1]);

        let mull_hand = my_hands.slice([0..bsz, 0..MULLIGAN_HAND_LEN, 0..D_MODEL]);
        let mull_w = linear_3d(&self.ptr_mulligan, mull_hand).reshape([bsz, MULLIGAN_HAND_LEN]);
        let mull_bits = ensure_dtype(self.mulligan_bits.clone(), w_dtype);
        let mulligan_logits = mull_w.matmul(mull_bits) + head_meta.clone().slice([0..bsz, 1..2]);

        let reroll_logits = head_meta.clone().slice([0..bsz, 2..18]);

        let sel_q = linear_2d(&self.ptr_select_q, ctx.clone()).reshape([bsz, 1, PTR_DIM]);
        let sel_k = linear_3d(&self.ptr_select_k, select_cands);
        let sel_ptr = sel_q
            .matmul(sel_k.swap_dims(1, 2))
            .mul_scalar(self.ptr_scale)
            .reshape([bsz, SELECT_CANDS_LEN]);
        let select_logits = sel_ptr + head_meta.slice([0..bsz, 18..23]);

        let logits = cast_f32(Tensor::cat(
            vec![
                sw_logits,
                skill_logits,
                play_logits,
                tune_logits,
                declare_end_logit,
                mulligan_logits,
                reroll_logits,
                select_logits,
                tech_logit,
            ],
            1,
        ));
        let penalty = cast_f32(action_mask).sub_scalar(1.0f32).mul_scalar(1e9f32);
        let log_probs = log_softmax(logits + penalty, 1);

        let p_h = silu(fast_rms_norm(
            linear_2d(&self.pwin_fc1, ctx),
            pure_f16_infer,
        ));
        let p_win_logit = cast_f32(linear_2d(&self.pwin_fc2, p_h).squeeze_dim::<1>(1));
        (log_probs, p_win_logit)
    }
}

// ---------------------------------------------------------------------------
// Model 1: v5.0 Baseline (`6S + 2C + 6F`, `d_ff = 2d = 768`, ReLU²)
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct V5Block {
    qkv: Linear,
    o_proj: Linear,
    cross_q: Option<Linear>,
    cross_o: Option<Linear>,
    relu_fc1: Linear,
    relu_fc2: Linear,
    scale: f32,
}

impl V5Block {
    fn new(has_cross: bool, device: &Device) -> Self {
        let (cross_q, cross_o) = if has_cross {
            (
                Some(
                    LinearConfig::new(D_MODEL, D_MODEL)
                        .with_bias(false)
                        .init(device),
                ),
                Some(
                    LinearConfig::new(D_MODEL, D_MODEL)
                        .with_bias(false)
                        .init(device),
                ),
            )
        } else {
            (None, None)
        };
        Self {
            qkv: LinearConfig::new(D_MODEL, D_MODEL * 3)
                .with_bias(false)
                .init(device),
            o_proj: LinearConfig::new(D_MODEL, D_MODEL)
                .with_bias(false)
                .init(device),
            cross_q,
            cross_o,
            relu_fc1: LinearConfig::new(D_MODEL, V5_D_FF)
                .with_bias(false)
                .init(device),
            relu_fc2: LinearConfig::new(V5_D_FF, D_MODEL)
                .with_bias(false)
                .init(device),
            scale: (HEAD_DIM as f32).sqrt().recip(),
        }
    }

    fn forward(&self, x: Tensor<3>, ctx_kv: &CtxKv<'_>, w_dtype: FloatDType) -> Tensor<3> {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let [bsz, seq, d] = x.dims();

        // 1. Core Self-Attention (32 x 32)
        let h1 = fast_rms_norm(x.clone(), pure_f16_infer);
        let mut qkv_parts = linear_3d(&self.qkv, h1).chunk(3, 2);
        let v_raw = qkv_parts.pop().unwrap();
        let k_raw = qkv_parts.pop().unwrap();
        let q_raw = qkv_parts.pop().unwrap();
        let v = v_raw.reshape([bsz, seq, N_HEADS, HEAD_DIM]).swap_dims(1, 2);
        let k = fast_rms_norm_swap12(k_raw.reshape([bsz, seq, N_HEADS, HEAD_DIM]), pure_f16_infer);
        let q = fast_rms_norm_swap12(q_raw.reshape([bsz, seq, N_HEADS, HEAD_DIM]), pure_f16_infer);
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(self.scale);
        let attn = safe_attn_softmax(scores, w_dtype);
        let self_out = attn.matmul(v).swap_dims(1, 2).reshape([bsz, seq, d]);
        let mut x = x + linear_3d(&self.o_proj, self_out);

        // 2. Optional Core -> Context Cross-Attention (32 x 64)
        if let (Some(cross_q), Some(cross_o)) = (&self.cross_q, &self.cross_o) {
            let h2 = fast_rms_norm(x.clone(), pure_f16_infer);
            let q_c = fast_rms_norm_swap12(
                linear_3d(cross_q, h2).reshape([bsz, seq, N_HEADS, HEAD_DIM]),
                pure_f16_infer,
            );
            let c_scores =
                q_c.matmul(ctx_kv.k_t.clone()).mul_scalar(self.scale) + ctx_kv.bias.clone();
            let c_attn = safe_attn_softmax(c_scores, w_dtype);
            let cross_out = c_attn
                .matmul(ctx_kv.v.clone())
                .swap_dims(1, 2)
                .reshape([bsz, seq, d]);
            x = x + linear_3d(cross_o, cross_out);
        }

        // 3. Ungated ReLU² FFN (`d_ff = 2d = 768`)
        let h3 = fast_rms_norm(x.clone(), pure_f16_infer);
        let r = relu(linear_3d(&self.relu_fc1, h3));
        x + linear_3d(&self.relu_fc2, r.clone() * r)
    }
}

#[derive(Module, Debug)]
struct V5BaselineNet {
    stem: TransformerStem,
    blocks: Vec<V5Block>,
    ctx_fc: Linear,
    head: PolicyAndPwinHead,
}

impl V5BaselineNet {
    fn new(device: &Device) -> Self {
        let blocks = (0..V5_LAYERS)
            .map(|i| V5Block::new(i == 0 || i + 1 == V5_LAYERS, device))
            .collect();
        Self {
            stem: TransformerStem::new(V5_GLOBAL_FEAT_DIM, device),
            blocks,
            ctx_fc: LinearConfig::new(D_MODEL * 3, D_MODEL).init(device),
            head: PolicyAndPwinHead::new(device),
        }
    }

    fn cast_float_dtype(mut self, dtype: FloatDType) -> Self {
        self.stem.cast_buffers(dtype);
        self.head.cast_buffers(dtype);
        map_float_params(self, dtype)
    }

    fn forward_infer(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
        w_dtype: FloatDType,
    ) -> (Tensor<2>, Tensor<1>) {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let stem_out = self.stem.encode(
            actor_obs,
            token_ids,
            char_equip_ids,
            V5_GLOBAL_FEAT_DIM,
            w_dtype,
        );
        let ctx_kv = CtxKv {
            k_t: &stem_out.k_ctx_t,
            v: &stem_out.v_ctx,
            bias: &stem_out.ctx_bias,
        };
        let mut core = stem_out.core;
        for blk in &self.blocks {
            core = blk.forward(core, &ctx_kv, w_dtype);
        }

        let bsz = core.dims()[0];
        let cls_tok = core
            .clone()
            .slice([
                0..bsz,
                GLOBAL_CLS_TOK_IDX..(GLOBAL_CLS_TOK_IDX + 1),
                0..D_MODEL,
            ])
            .reshape([bsz, D_MODEL]);
        let core_mean = core.clone().mean_dim(1).reshape([bsz, D_MODEL]);
        let ctx = silu(fast_rms_norm(
            linear_2d(
                &self.ctx_fc,
                Tensor::cat(vec![cls_tok, core_mean, stem_out.g_proj], 1),
            ),
            pure_f16_infer,
        ));

        let select_cands = stem_out.ctx_tok.clone().slice([
            0..bsz,
            SELECT_CANDS_CTX_START..(SELECT_CANDS_CTX_START + SELECT_CANDS_LEN),
            0..D_MODEL,
        ]);
        let my_summons = stem_out.ctx_tok.slice([
            0..bsz,
            MY_SUMMONS_CTX_START..(MY_SUMMONS_CTX_START + MY_SUMMONS_LEN),
            0..D_MODEL,
        ]);
        self.head.forward(
            &core,
            PolicyInputs {
                ctx,
                my_summons,
                select_cands,
                hand_bank_oh: stem_out.hand_bank_oh,
                action_mask,
            },
            w_dtype,
        )
    }
}

// ---------------------------------------------------------------------------
// Model 2: v6.0 Alt-A1-Fixed + H3 + Qwen Gate
// Layout: L0[C+S+F] -> L1[F] -> L2[S+F] -> L3[C+F] -> L4[F] -> L5[S+F]
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct ResReluSqBlock2D {
    fc1: Linear,
    fc2: Linear,
}

impl ResReluSqBlock2D {
    fn new(d: usize, d_ff: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(d, d_ff).with_bias(false).init(device),
            fc2: LinearConfig::new(d_ff, d).with_bias(false).init(device),
        }
    }

    fn forward(&self, x: Tensor<2>, pure_f16_infer: bool) -> Tensor<2> {
        let h = fast_rms_norm(x.clone(), pure_f16_infer);
        let r = relu(linear_2d(&self.fc1, h));
        x + linear_2d(&self.fc2, r.clone() * r)
    }
}

#[derive(Module, Debug)]
struct V6CrossSublayer {
    cross_q: Linear,
    cross_gate: Linear,
    cross_o: Linear,
    scale: f32,
}

impl V6CrossSublayer {
    fn new(device: &Device) -> Self {
        Self {
            cross_q: LinearConfig::new(D_MODEL, D_MODEL)
                .with_bias(false)
                .init(device),
            cross_gate: LinearConfig::new(D_MODEL, N_HEADS)
                .with_bias(false)
                .init(device),
            cross_o: LinearConfig::new(D_MODEL, D_MODEL)
                .with_bias(false)
                .init(device),
            scale: (HEAD_DIM as f32).sqrt().recip(),
        }
    }

    fn forward(&self, x: Tensor<3>, ctx_kv: &CtxKv<'_>, w_dtype: FloatDType) -> Tensor<3> {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let [bsz, seq, d] = x.dims();
        let h = fast_rms_norm(x.clone(), pure_f16_infer);
        let q_c = fast_rms_norm_swap12(
            linear_3d(&self.cross_q, h.clone()).reshape([bsz, seq, N_HEADS, HEAD_DIM]),
            pure_f16_infer,
        );
        let gate = sigmoid(linear_3d(&self.cross_gate, h))
            .reshape([bsz, seq, N_HEADS, 1])
            .swap_dims(1, 2);
        let c_scores = q_c.matmul(ctx_kv.k_t.clone()).mul_scalar(self.scale) + ctx_kv.bias.clone();
        let c_attn = safe_attn_softmax(c_scores, w_dtype);
        let cross_out = (c_attn.matmul(ctx_kv.v.clone()) * gate)
            .swap_dims(1, 2)
            .reshape([bsz, seq, d]);
        x + linear_3d(&self.cross_o, cross_out)
    }
}

#[derive(Module, Debug)]
struct V6SelfSublayer {
    qkv: Linear,
    self_gate: Linear,
    o_proj: Linear,
    scale: f32,
}

impl V6SelfSublayer {
    fn new(device: &Device) -> Self {
        Self {
            qkv: LinearConfig::new(D_MODEL, D_MODEL * 3)
                .with_bias(false)
                .init(device),
            self_gate: LinearConfig::new(D_MODEL, N_HEADS)
                .with_bias(false)
                .init(device),
            o_proj: LinearConfig::new(D_MODEL, D_MODEL)
                .with_bias(false)
                .init(device),
            scale: (HEAD_DIM as f32).sqrt().recip(),
        }
    }

    fn forward(
        &self,
        x: Tensor<3>,
        w_dtype: FloatDType,
        export_kv: bool,
    ) -> (Tensor<3>, Option<(Tensor<4>, Tensor<4>)>) {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let [bsz, seq, d] = x.dims();
        let h = fast_rms_norm(x.clone(), pure_f16_infer);
        let mut qkv_parts = linear_3d(&self.qkv, h.clone()).chunk(3, 2);
        let v_raw = qkv_parts.pop().unwrap();
        let k_raw = qkv_parts.pop().unwrap();
        let q_raw = qkv_parts.pop().unwrap();
        let gate = sigmoid(linear_3d(&self.self_gate, h))
            .reshape([bsz, seq, N_HEADS, 1])
            .swap_dims(1, 2);

        let v = v_raw.reshape([bsz, seq, N_HEADS, HEAD_DIM]).swap_dims(1, 2);
        let k_t =
            fast_rms_norm_swap12(k_raw.reshape([bsz, seq, N_HEADS, HEAD_DIM]), pure_f16_infer)
                .swap_dims(2, 3);
        let q = fast_rms_norm_swap12(q_raw.reshape([bsz, seq, N_HEADS, HEAD_DIM]), pure_f16_infer);

        let (scores, exported) = if export_kv {
            let kt_exp = k_t.clone();
            let v_exp = v.clone();
            (q.matmul(k_t).mul_scalar(self.scale), Some((kt_exp, v_exp)))
        } else {
            (q.matmul(k_t).mul_scalar(self.scale), None)
        };
        let attn = safe_attn_softmax(scores, w_dtype);
        let self_out = (attn.matmul(v) * gate)
            .swap_dims(1, 2)
            .reshape([bsz, seq, d]);
        (x + linear_3d(&self.o_proj, self_out), exported)
    }
}

#[derive(Module, Debug)]
struct V6Block {
    cross: Option<V6CrossSublayer>,
    self_attn: Option<V6SelfSublayer>,
    relu_fc1: Linear,
    relu_fc2: Linear,
}

impl V6Block {
    fn new(has_cross: bool, has_self: bool, device: &Device) -> Self {
        Self {
            cross: has_cross.then(|| V6CrossSublayer::new(device)),
            self_attn: has_self.then(|| V6SelfSublayer::new(device)),
            relu_fc1: LinearConfig::new(D_MODEL, V6_D_FF)
                .with_bias(false)
                .init(device),
            relu_fc2: LinearConfig::new(V6_D_FF, D_MODEL)
                .with_bias(false)
                .init(device),
        }
    }

    fn forward(
        &self,
        mut x: Tensor<3>,
        ctx_kv: &CtxKv<'_>,
        w_dtype: FloatDType,
        export_kv: bool,
    ) -> (Tensor<3>, Option<(Tensor<4>, Tensor<4>)>) {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        // Order matches Alt-A1-Fixed: Cross -> Self -> FFN
        if let Some(cross) = &self.cross {
            x = cross.forward(x, ctx_kv, w_dtype);
        }
        let exported = if let Some(self_attn) = &self.self_attn {
            let (x_next, kv) = self_attn.forward(x, w_dtype, export_kv);
            x = x_next;
            kv
        } else {
            None
        };
        let h_f = fast_rms_norm(x.clone(), pure_f16_infer);
        let r = relu(linear_3d(&self.relu_fc1, h_f));
        (x + linear_3d(&self.relu_fc2, r.clone() * r), exported)
    }
}

#[derive(Module, Debug)]
struct V6AltA1Net {
    stem: TransformerStem,
    blocks: Vec<V6Block>,
    // Reused-KV `[9] x 32` ptr cross-attention updating `select_cands[5]` + `my_summons[4]`
    // against L5's self-attention K/V cache from `core`.
    ptr_cross_q: Linear,
    ptr_cross_o: Linear,
    ctx_fc: Linear,
    // H3: 3-block ResReLU²(384 -> 768 -> 384) post-pooling head
    h3_blocks: Vec<ResReluSqBlock2D>,
    head: PolicyAndPwinHead,
    attn_scale: f32,
}

impl V6AltA1Net {
    fn new(device: &Device) -> Self {
        // L0[C+S+F] -> L1[F] -> L2[S+F] -> L3[C+F] -> L4[F] -> L5[S+F]
        let layout: [(bool, bool); 6] = [
            (true, true),
            (false, false),
            (false, true),
            (true, false),
            (false, false),
            (false, true),
        ];
        let blocks = layout
            .into_iter()
            .map(|(has_cross, has_self)| V6Block::new(has_cross, has_self, device))
            .collect();
        let h3_blocks = (0..H3_BLOCKS)
            .map(|_| ResReluSqBlock2D::new(D_MODEL, H3_D_FF, device))
            .collect();
        Self {
            stem: TransformerStem::new(V6_GLOBAL_FEAT_DIM, device),
            blocks,
            ptr_cross_q: LinearConfig::new(D_MODEL, D_MODEL)
                .with_bias(false)
                .init(device),
            ptr_cross_o: LinearConfig::new(D_MODEL, D_MODEL)
                .with_bias(false)
                .init(device),
            ctx_fc: LinearConfig::new(D_MODEL * 3, D_MODEL).init(device),
            h3_blocks,
            head: PolicyAndPwinHead::new(device),
            attn_scale: (HEAD_DIM as f32).sqrt().recip(),
        }
    }

    fn cast_float_dtype(mut self, dtype: FloatDType) -> Self {
        self.stem.cast_buffers(dtype);
        self.head.cast_buffers(dtype);
        map_float_params(self, dtype)
    }

    fn forward_infer(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
        w_dtype: FloatDType,
    ) -> (Tensor<2>, Tensor<1>) {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let stem_out = self.stem.encode(
            actor_obs,
            token_ids,
            char_equip_ids,
            V6_GLOBAL_FEAT_DIM,
            w_dtype,
        );
        let ctx_kv = CtxKv {
            k_t: &stem_out.k_ctx_t,
            v: &stem_out.v_ctx,
            bias: &stem_out.ctx_bias,
        };
        let mut core = stem_out.core;
        let last_idx = self.blocks.len() - 1;
        let mut last_kv: Option<(Tensor<4>, Tensor<4>)> = None;
        for (i, blk) in self.blocks.iter().enumerate() {
            let (next_core, kv) = blk.forward(core, &ctx_kv, w_dtype, i == last_idx);
            core = next_core;
            if kv.is_some() {
                last_kv = kv;
            }
        }
        let (last_k_t, last_v) = last_kv.expect("L5 must export self-attention K/V");

        let bsz = core.dims()[0];
        // Reused-KV `[9] x 32` ptr cross-attn on contiguous `select_cands[5] + my_summons[4]`
        let ptr_in = stem_out.ctx_tok.slice([0..bsz, 0..PTR_CTX_LEN, 0..D_MODEL]);
        let h_p = fast_rms_norm(ptr_in.clone(), pure_f16_infer);
        let q_p = fast_rms_norm_swap12(
            linear_3d(&self.ptr_cross_q, h_p).reshape([bsz, PTR_CTX_LEN, N_HEADS, HEAD_DIM]),
            pure_f16_infer,
        );
        let p_scores = q_p.matmul(last_k_t).mul_scalar(self.attn_scale);
        let p_attn = safe_attn_softmax(p_scores, w_dtype);
        let p_out = p_attn
            .matmul(last_v)
            .swap_dims(1, 2)
            .reshape([bsz, PTR_CTX_LEN, D_MODEL]);
        let ptr_tok = ptr_in + linear_3d(&self.ptr_cross_o, p_out);
        let select_cands = ptr_tok
            .clone()
            .slice([0..bsz, 0..SELECT_CANDS_LEN, 0..D_MODEL]);
        let my_summons = ptr_tok.slice([0..bsz, SELECT_CANDS_LEN..PTR_CTX_LEN, 0..D_MODEL]);

        // Pooled context + H3 3-block ResReLU²(384 -> 768 -> 384)
        let cls_tok = core
            .clone()
            .slice([
                0..bsz,
                GLOBAL_CLS_TOK_IDX..(GLOBAL_CLS_TOK_IDX + 1),
                0..D_MODEL,
            ])
            .reshape([bsz, D_MODEL]);
        let core_mean = core.clone().mean_dim(1).reshape([bsz, D_MODEL]);
        let mut ctx = silu(fast_rms_norm(
            linear_2d(
                &self.ctx_fc,
                Tensor::cat(vec![cls_tok, core_mean, stem_out.g_proj], 1),
            ),
            pure_f16_infer,
        ));
        for blk in &self.h3_blocks {
            ctx = blk.forward(ctx, pure_f16_infer);
        }

        self.head.forward(
            &core,
            PolicyInputs {
                ctx,
                my_summons,
                select_cands,
                hand_bank_oh: stem_out.hand_bank_oh,
                action_mask,
            },
            w_dtype,
        )
    }
}

// ---------------------------------------------------------------------------
// Model 3: v6.0 Distilled Fast Leaf (DeepSets + SharedHand, W=512, L=4, 2xFF)
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct FastLeafNet {
    dense_to_vocab: Tensor<1, Int>,
    static_sem: Tensor<2>,
    id_emb: Embedding,
    ent_fc: Linear,
    hand_fc: Linear,
    global_fc: Linear,
    fuse_fc: Linear,
    blocks: Vec<ResReluSqBlock2D>,
    pwin_fc1: Linear,
    pwin_fc2: Linear,
    policy_head: Linear,
    v_head: Linear,
}

impl FastLeafNet {
    fn new(device: &Device) -> Self {
        let dense_lut = build_dense_to_vocab_lut();
        let dense_to_vocab = Tensor::<1, Int>::from_data(dense_lut.as_slice(), device);
        let sem_table = build_static_sem_table();
        let static_sem = Tensor::<1>::from_data(sem_table.as_slice(), device)
            .reshape([VOCAB_SIZE, STATIC_SEM_DIM]);
        let blocks = (0..FAST_LEAF_BLOCKS)
            .map(|_| ResReluSqBlock2D::new(FAST_LEAF_WIDTH, FAST_LEAF_D_FF, device))
            .collect();
        // Fusion input: g_proj (256) + ent mean+max (512) + hand mean+max (512) = 1280
        let fuse_in_dim = FAST_LEAF_ENT_DIM * 5;
        Self {
            dense_to_vocab,
            static_sem,
            id_emb: EmbeddingConfig::new(VOCAB_SIZE, EMB_DIM).init(device),
            ent_fc: LinearConfig::new(TOKEN_IN_DIM, FAST_LEAF_ENT_DIM)
                .with_bias(false)
                .init(device),
            hand_fc: LinearConfig::new(TOKEN_IN_DIM, FAST_LEAF_ENT_DIM)
                .with_bias(false)
                .init(device),
            global_fc: LinearConfig::new(V6_GLOBAL_FEAT_DIM, FAST_LEAF_ENT_DIM).init(device),
            fuse_fc: LinearConfig::new(fuse_in_dim, FAST_LEAF_WIDTH).init(device),
            blocks,
            pwin_fc1: LinearConfig::new(FAST_LEAF_WIDTH, FAST_LEAF_WIDTH / 2).init(device),
            pwin_fc2: LinearConfig::new(FAST_LEAF_WIDTH / 2, 1).init(device),
            policy_head: LinearConfig::new(FAST_LEAF_WIDTH, ACTION_SPACE_SIZE).init(device),
            v_head: LinearConfig::new(FAST_LEAF_WIDTH, 1).init(device),
        }
    }

    fn cast_float_dtype(mut self, dtype: FloatDType) -> Self {
        if self.static_sem.dtype() != DType::from(dtype) {
            self.static_sem = self.static_sem.clone().cast(dtype);
        }
        map_float_params(self, dtype)
    }

    fn forward_infer(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
        w_dtype: FloatDType,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        let pure_f16_infer = w_dtype == FloatDType::F16;
        let actor_obs = ensure_dtype(actor_obs, w_dtype);
        let [bsz, _] = actor_obs.dims();
        let g_feat = actor_obs.clone().slice([0..bsz, 0..V6_GLOBAL_FEAT_DIM]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                V6_GLOBAL_FEAT_DIM..(V6_GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        let mask_scale = if w_dtype == FloatDType::F16 {
            1e4f32
        } else {
            1e9f32
        };
        let ent_absent = t_feat
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..1])
            .lower_elem(0.5)
            .float()
            .cast(w_dtype);
        let ent_present = ent_absent.clone().sub_scalar(1.0f32).mul_scalar(-1.0f32);
        let hand_absent = ent_absent.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            0..1,
        ]);
        let hand_present = hand_absent.clone().sub_scalar(1.0f32).mul_scalar(-1.0f32);

        let tok_mapped = remap_dense_ids(&self.dense_to_vocab, token_ids);
        let id_vec = embed_ids(&self.id_emb, tok_mapped.clone(), w_dtype);
        let sem_vec = lookup_static_sem(&self.static_sem, tok_mapped, w_dtype);
        let t_in = Tensor::cat(vec![t_feat, id_vec, sem_vec], 2); // [B, 96, 88]
        let hand_in = t_in.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            0..TOKEN_IN_DIM,
        ]);

        // Shared entity DeepSets encoder (`[B, 96, 88] -> [B, 96, 256]` -> mean+max `[B, 512]`)
        let ent_h = silu(fast_rms_norm(linear_3d(&self.ent_fc, t_in), pure_f16_infer));
        let ent_cnt = ent_present
            .clone()
            .sum_dim(1)
            .clamp(1.0f32, NUM_ENTITY_TOKENS as f32);
        let ent_mean = ((ent_h.clone() * ent_present).sum_dim(1) * ent_cnt.recip())
            .reshape([bsz, FAST_LEAF_ENT_DIM]);
        let ent_max = (ent_h + ent_absent.mul_scalar(-mask_scale))
            .max_dim(1)
            .reshape([bsz, FAST_LEAF_ENT_DIM]);

        // Shared hand DeepSets encoder (`[B, 10, 88] -> [B, 10, 256]` -> mean+max `[B, 512]`)
        let hand_h = silu(fast_rms_norm(
            linear_3d(&self.hand_fc, hand_in),
            pure_f16_infer,
        ));
        let hand_cnt = hand_present
            .clone()
            .sum_dim(1)
            .clamp(1.0f32, MY_HANDS_LEN as f32);
        let hand_mean = ((hand_h.clone() * hand_present).sum_dim(1) * hand_cnt.recip())
            .reshape([bsz, FAST_LEAF_ENT_DIM]);
        let hand_max = (hand_h + hand_absent.mul_scalar(-mask_scale))
            .max_dim(1)
            .reshape([bsz, FAST_LEAF_ENT_DIM]);

        let g_proj = silu(fast_rms_norm(
            linear_2d(&self.global_fc, g_feat),
            pure_f16_infer,
        ));
        let mut x = silu(fast_rms_norm(
            linear_2d(
                &self.fuse_fc,
                Tensor::cat(vec![g_proj, ent_mean, ent_max, hand_mean, hand_max], 1),
            ),
            pure_f16_infer,
        ));
        for blk in &self.blocks {
            x = blk.forward(x, pure_f16_infer);
        }

        let p_h = silu(fast_rms_norm(
            linear_2d(&self.pwin_fc1, x.clone()),
            pure_f16_infer,
        ));
        let p_win_logit = cast_f32(linear_2d(&self.pwin_fc2, p_h).squeeze_dim::<1>(1));
        let v_leaf = cast_f32(linear_2d(&self.v_head, x.clone()).squeeze_dim::<1>(1));
        let raw_logits = cast_f32(linear_2d(&self.policy_head, x));
        let penalty = cast_f32(action_mask).sub_scalar(1.0f32).mul_scalar(1e9f32);
        let log_probs = log_softmax(raw_logits + penalty, 1);
        (log_probs, p_win_logit, v_leaf)
    }
}

// ---------------------------------------------------------------------------
// Deterministic synthetic inputs (no `rand` dependency)
// ---------------------------------------------------------------------------

struct BenchInputs {
    obs_v5: Tensor<2>,
    obs_v6: Tensor<2>,
    token_ids: Tensor<2, Int>,
    char_equip_ids: Tensor<2, Int>,
    action_mask: Tensor<2>,
}

fn next_lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn make_obs_tensor(
    device: &Device,
    bsz: usize,
    global_dim: usize,
    dtype: FloatDType,
    seed: u32,
) -> Tensor<2> {
    let obs_dim = global_dim + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM;
    let mut data = vec![0.0f32; bsz * obs_dim];
    let mut rng = seed;
    for b in 0..bsz {
        let base = b * obs_dim;
        for slot in &mut data[base..base + global_dim] {
            let u = (next_lcg(&mut rng) >> 8) as f32 / ((1u32 << 24) as f32);
            *slot = u - 0.5;
        }
        for tok in 0..NUM_ENTITY_TOKENS {
            let t_base = base + global_dim + tok * TOKEN_FEAT_DIM;
            let present = tok < CORE_TOKENS || tok < 80 || tok == OPP_DECK_TOK_IDX;
            data[t_base] = if present { 1.0 } else { 0.0 };
            for slot in &mut data[t_base + 1..t_base + TOKEN_FEAT_DIM] {
                let u = (next_lcg(&mut rng) >> 8) as f32 / ((1u32 << 24) as f32);
                *slot = if present { (u - 0.5) * 0.8 } else { 0.0 };
            }
            if (MY_HANDS_TOK_START..MY_HANDS_TOK_START + MY_HANDS_LEN).contains(&tok) {
                data[t_base + HAND_BANK_FEAT_START..t_base + HAND_BANK_FEAT_END].fill(0.0);
                let bank = (tok + b) % PTR_BANKS;
                data[t_base + HAND_BANK_FEAT_START + bank] = 1.0;
            }
        }
    }
    Tensor::<1>::from_data(data.as_slice(), device)
        .reshape([bsz, obs_dim])
        .cast(dtype)
}

fn make_inputs(device: &Device, bsz: usize, dtype: FloatDType) -> BenchInputs {
    let obs_v5 = make_obs_tensor(
        device,
        bsz,
        V5_GLOBAL_FEAT_DIM,
        dtype,
        0x1234_5678 ^ bsz as u32,
    );
    let obs_v6 = make_obs_tensor(
        device,
        bsz,
        V6_GLOBAL_FEAT_DIM,
        dtype,
        0x9E37_79B9 ^ bsz as u32,
    );

    let mut rng = 0xCAFE_BABEu32 ^ bsz as u32;
    let mut tok_data = vec![0i32; bsz * NUM_ENTITY_TOKENS];
    for b in 0..bsz {
        for tok in 0..NUM_ENTITY_TOKENS {
            let present = tok < CORE_TOKENS || tok < 80 || tok == OPP_DECK_TOK_IDX;
            if present {
                tok_data[b * NUM_ENTITY_TOKENS + tok] =
                    1 + (next_lcg(&mut rng) as usize % (DENSE_VOCAB_SIZE - 1)) as i32;
            }
        }
    }
    let token_ids =
        Tensor::<1, Int>::from_data(tok_data.as_slice(), device).reshape([bsz, NUM_ENTITY_TOKENS]);

    let mut eq_data = vec![0i32; bsz * CHAR_EQUIP_SLOTS];
    for slot in &mut eq_data {
        if (next_lcg(&mut rng) & 1) != 0 {
            *slot = 200 + (next_lcg(&mut rng) as usize % 1400) as i32;
        }
    }
    let char_equip_ids =
        Tensor::<1, Int>::from_data(eq_data.as_slice(), device).reshape([bsz, CHAR_EQUIP_SLOTS]);

    let mut mask_data = vec![0.0f32; bsz * ACTION_SPACE_SIZE];
    for b in 0..bsz {
        let base = b * ACTION_SPACE_SIZE;
        mask_data[base] = 1.0; // always keep idx 0 legal for sync readback
        mask_data[base + 67] = 1.0; // DeclareEnd
        for k in 0..22 {
            let idx = (k * 5 + b) % ACTION_SPACE_SIZE;
            mask_data[base + idx] = 1.0;
        }
    }
    let action_mask =
        Tensor::<1>::from_data(mask_data.as_slice(), device).reshape([bsz, ACTION_SPACE_SIZE]);

    BenchInputs {
        obs_v5,
        obs_v6,
        token_ids,
        char_equip_ids,
        action_mask,
    }
}

// ---------------------------------------------------------------------------
// Timing harness
// ---------------------------------------------------------------------------

struct TimingStats {
    median_ms: f64,
    p90_ms: f64,
}

fn measure_ms<F>(warmup: usize, iters: usize, mut f: F) -> TimingStats
where
    F: FnMut(),
{
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median_ms = if n.is_multiple_of(2) {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    } else {
        samples[n / 2]
    };
    let p90_idx = ((n * 9).div_ceil(10)).saturating_sub(1).min(n - 1);
    let p90_ms = samples[p90_idx];
    TimingStats { median_ms, p90_ms }
}

struct ModelRow {
    name: &'static str,
    params: usize,
    per_batch: Vec<(usize, TimingStats)>,
}

fn print_usage() {
    println!(
        "Usage: bench_fast_leaf [--precision f16|bf16|f32] [--iters N] [--warmup W] [--batches 1,8,16,32]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }

    let w_dtype = arg_val(&args, "--precision")
        .map(|s| parse_precision(&s))
        .unwrap_or_else(default_infer_dtype);
    let iters: usize = arg_val(&args, "--iters")
        .map(|s| s.parse().expect("invalid --iters"))
        .unwrap_or(40);
    let warmup: usize = arg_val(&args, "--warmup")
        .map(|s| s.parse().expect("invalid --warmup"))
        .unwrap_or(8);
    let batches = arg_val(&args, "--batches")
        .map(|s| parse_batches(&s))
        .unwrap_or_else(|| vec![1, 8, 16, 32]);
    assert!(iters > 0, "--iters must be > 0");

    let device = init_optimal_device();

    let v5 = V5BaselineNet::new(&device).cast_float_dtype(w_dtype);
    let v6 = V6AltA1Net::new(&device).cast_float_dtype(w_dtype);
    let fast_leaf = FastLeafNet::new(&device).cast_float_dtype(w_dtype);

    let v5_params = count_params(&v5);
    let v6_params = count_params(&v6);
    let fast_params = count_params(&fast_leaf);

    let mut rows = vec![
        ModelRow {
            name: "v5.0 Baseline",
            params: v5_params,
            per_batch: Vec::with_capacity(batches.len()),
        },
        ModelRow {
            name: "v6.0 Alt-A1-Fixed + H3 + Qwen Gate",
            params: v6_params,
            per_batch: Vec::with_capacity(batches.len()),
        },
        ModelRow {
            name: "v6.0 Distilled Fast Leaf",
            params: fast_params,
            per_batch: Vec::with_capacity(batches.len()),
        },
    ];

    for &b in &batches {
        let inp = make_inputs(&device, b, w_dtype);

        let s_v5 = measure_ms(warmup, iters, || {
            let (lp, pw) = v5.forward_infer(
                inp.obs_v5.clone(),
                inp.token_ids.clone(),
                inp.char_equip_ids.clone(),
                inp.action_mask.clone(),
                w_dtype,
            );
            // Force execution of both policy and p_win branches with a single-scalar sync.
            #[allow(clippy::single_range_in_vec_init)]
            let sync = (lp.slice([0..1, 0..1]).reshape([1]) + pw.slice([0..1])).into_data();
            black_box(sync);
        });
        rows[0].per_batch.push((b, s_v5));

        let s_v6 = measure_ms(warmup, iters, || {
            let (lp, pw) = v6.forward_infer(
                inp.obs_v6.clone(),
                inp.token_ids.clone(),
                inp.char_equip_ids.clone(),
                inp.action_mask.clone(),
                w_dtype,
            );
            #[allow(clippy::single_range_in_vec_init)]
            let sync = (lp.slice([0..1, 0..1]).reshape([1]) + pw.slice([0..1])).into_data();
            black_box(sync);
        });
        rows[1].per_batch.push((b, s_v6));

        let s_fl = measure_ms(warmup, iters, || {
            let (lp, pw, vl) = fast_leaf.forward_infer(
                inp.obs_v6.clone(),
                inp.token_ids.clone(),
                inp.action_mask.clone(),
                w_dtype,
            );
            #[allow(clippy::single_range_in_vec_init)]
            let sync = (lp.slice([0..1, 0..1]).reshape([1]) + pw.slice([0..1]) + vl.slice([0..1]))
                .into_data();
            black_box(sync);
        });
        rows[2].per_batch.push((b, s_fl));
    }

    println!("# v6.0 Inference Architecture Micro-Benchmark (Burn 0.22)");
    println!("- Backend: `{}`", backend_name());
    println!("- Precision: `{}`", dtype_name(w_dtype));
    println!(
        "- Warmup: {warmup} iters | Timed: {iters} iters | Batches: {:?}",
        batches
    );
    println!("- Sync: single-scalar `into_data()` combining policy & value outputs");
    println!();
    println!("| Model | Params | FP16 (MiB) | FP32 (MiB) |");
    println!("| --- | ---: | ---: | ---: |");
    for row in &rows {
        let fp16_mib = (row.params * 2) as f64 / (1024.0 * 1024.0);
        let fp32_mib = (row.params * 4) as f64 / (1024.0 * 1024.0);
        println!(
            "| {} | {} | {:.2} | {:.2} |",
            row.name,
            format_commas(row.params),
            fp16_mib,
            fp32_mib
        );
    }
    println!();
    println!("| Model | B | Median (ms) | p90 (ms) | Speedup vs v5.0 | Samples/s |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");
    for (bi, &b) in batches.iter().enumerate() {
        let base_med = rows[0].per_batch[bi].1.median_ms;
        for row in &rows {
            let st = &row.per_batch[bi].1;
            let speedup = base_med / st.median_ms.max(1e-9);
            let sps = (b as f64) / (st.median_ms.max(1e-9) / 1000.0);
            println!(
                "| {} | {} | {:.3} | {:.3} | {:.2}x | {:.0} |",
                row.name, b, st.median_ms, st.p90_ms, speedup, sps
            );
        }
    }
    println!();
    if let Some(bi) = batches.iter().position(|&b| b == 16) {
        let v5_med = rows[0].per_batch[bi].1.median_ms;
        let fl_med = rows[2].per_batch[bi].1.median_ms;
        let ratio = v5_med / fl_med.max(1e-9);
        let status = if ratio > 2.5 { "PASS" } else { "FAIL" };
        println!(
            "Gate check (Fast Leaf vs v5.0 Baseline at B=16): {:.2}x -> {status} (> 2.5x)",
            ratio
        );
    } else {
        println!("Gate check skipped: B=16 not included in --batches.");
    }
}
