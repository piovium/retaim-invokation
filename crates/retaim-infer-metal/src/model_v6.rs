// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// End-to-end native Apple Silicon Metal forward pass for `RetaimNet` v6.0-final
// (`Alt-A1-Fixed + Qwen Gate + ReLU²/SwiGLU + 5-bank pointer + p_win + belief + oracle`).
//
// Executes an entire batch (`B = 1..=128`) inside a SINGLE `MTLCommandBuffer` using a
// persistent bump-allocated Unified Memory `SharedArena` (zero per-call buffer allocations).

use std::cell::RefCell;
use std::path::Path;

use half::f16;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS, DENSE_VOCAB_SIZE,
    GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, STATIC_SEM_DIM, TOKEN_FEAT_DIM, VOCAB_SIZE,
    build_dense_to_vocab_lut, build_static_sem_table,
};
use retaim_search::evaluator::{
    LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator,
};

use crate::engine::{
    ARENA_ALIGN_BYTES, BatchTiming, GemmConfig, MetalEngine, Pointer5BankConfig, RmsNormConfig,
    SdpaConfig, SdpaMaskMode, SharedBuffer,
};
use crate::error::MetalError;
use crate::model_v7::MetalRetaimV7;
use crate::model_v9::MetalRetaimV9;
use crate::weights::{CheckpointMetadata, MappedCheckpoint, MetalWeightStore, WeightDType};

/// Maximum batch size executed in a single Metal command buffer.
/// Larger batches are transparently chunked into sub-batches of at most `MAX_METAL_BATCH`.
pub const MAX_METAL_BATCH: usize = 128;

pub(crate) const EMB_DIM: usize = 32;
pub(crate) const PTR_DIM: usize = 32;
pub(crate) const PTR_CTX_LEN: usize = 9;
pub(crate) const TOTAL_CHARS_LEN: usize = 6;
pub(crate) const MY_HANDS_LEN: usize = 10;
pub(crate) const TOKEN_IN_DIM: usize = TOKEN_FEAT_DIM + EMB_DIM + STATIC_SEM_DIM; // 120
pub(crate) const TOKEN_IN_PADDED_DIM: usize = 128; // padded for gemm_f16_simdgroup_64x64_fast (K % 16 == 0)
pub(crate) const CHAR_EQUIP_IN_DIM: usize = EMB_DIM + STATIC_SEM_DIM; // 96
pub(crate) const HEAD_META_DIM: usize = 23;
pub(crate) const REGISTER_TOK_IDX: usize = CORE_TOKENS - 1; // 31

const _: () = assert!(TOKEN_IN_DIM == 120);
const _: () = assert!(TOKEN_IN_PADDED_DIM == 128);
const _: () = assert!(CHAR_EQUIP_IN_DIM == 96);
const _: () = assert!(GLOBAL_FEAT_DIM == 144);
const _: () = assert!(ACTOR_OBS_DIM == 2448);
const _: () = assert!(NUM_ENTITY_TOKENS == 96);
const _: () = assert!(CORE_TOKENS == 32);
const _: () = assert!(CONTEXT_TOKENS == 64);
const _: () = assert!(CHAR_EQUIP_SLOTS == 24);
const _: () = assert!(PRIVILEGED_DIM == 64);
const _: () = assert!(ACTION_SPACE_SIZE == 122);

/// `Alt-A1-Fixed` layer schedule returning `(has_cross, has_self)` for block `layer` of `n_layers`.
#[inline]
pub const fn layer_schedule(layer: usize, n_layers: usize) -> (bool, bool) {
    let is_mid_cross = n_layers >= 4 && layer == n_layers / 2;
    let has_cross = (layer == 0) || is_mid_cross;
    let has_self = (layer == 0)
        || (layer.is_multiple_of(2) && !is_mid_cross && (layer + 2 < n_layers))
        || (layer + 1 == n_layers);
    (has_cross, has_self)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForwardMode {
    Search,
    SearchWithBelief,
    SearchWithOracle,
}

pub(crate) struct CrossAttnWeights {
    pub(crate) cross_q: SharedBuffer,
    pub(crate) cross_gate: SharedBuffer,
    pub(crate) cross_o: SharedBuffer,
}

pub(crate) struct SelfAttnWeights {
    pub(crate) qkv: SharedBuffer,
    pub(crate) self_gate: SharedBuffer,
    pub(crate) o_proj: SharedBuffer,
}

pub(crate) enum FfnWeights {
    ReLuSq {
        fc1: SharedBuffer,
        fc2: SharedBuffer,
        d_ff: usize,
    },
    SwiGlu {
        gate_up: SharedBuffer,
        down: SharedBuffer,
        d_ff: usize,
    },
}

pub(crate) struct HybridBlockWeights {
    pub(crate) cross: Option<CrossAttnWeights>,
    pub(crate) self_attn: Option<SelfAttnWeights>,
    pub(crate) ffn: FfnWeights,
}

pub(crate) struct ResReLuSqWeights {
    pub(crate) fc1: SharedBuffer,
    pub(crate) fc2: SharedBuffer,
}

pub(crate) struct OracleCriticWeights {
    pub(crate) critic_fc1_w: SharedBuffer,
    pub(crate) critic_fc1_b: SharedBuffer,
    pub(crate) critic_h3: Vec<ResReLuSqWeights>,
    pub(crate) critic_win_w: SharedBuffer,
    pub(crate) critic_win_b: SharedBuffer,
}

struct V6Weights {
    vocab_size: usize,
    d_pwin: usize,
    // Static LUTs
    dense_to_vocab: SharedBuffer,
    static_sem: SharedBuffer,
    // Input / Embedding
    id_emb_w: SharedBuffer,
    equip_slot_emb_w: SharedBuffer,
    char_equip_fc_w: SharedBuffer,
    global_fc_w: SharedBuffer,
    global_fc_b: SharedBuffer,
    token_fc_w_padded: SharedBuffer,
    core_pos_emb_w: SharedBuffer,
    ctx_pos_emb_w: SharedBuffer,
    // Backbone
    cross_kv_w: SharedBuffer,
    blocks: Vec<HybridBlockWeights>,
    ptr_ctx_q_w: SharedBuffer,
    ptr_ctx_gate_w: SharedBuffer,
    ptr_ctx_o_w: SharedBuffer,
    ctx_fc_w: SharedBuffer,
    ctx_fc_b: SharedBuffer,
    actor_h3: Vec<ResReLuSqWeights>,
    // Packed policy heads
    ptr32_w: SharedBuffer,
    policy_scalar_w: SharedBuffer,
    head_meta_b: SharedBuffer,
    // Public value & belief heads
    pwin_fc1_w: SharedBuffer,
    pwin_fc1_b: SharedBuffer,
    pwin_fc2_w: SharedBuffer,
    pwin_fc2_b: SharedBuffer,
    belief_fc1_w: SharedBuffer,
    belief_fc1_b: SharedBuffer,
    belief_fc2_w: SharedBuffer,
    belief_fc2_b: SharedBuffer,
    // Optional asymmetric oracle critic
    oracle: Option<OracleCriticWeights>,
}

pub(crate) fn is_v6_metal_allowed_unused_key(key: &str) -> bool {
    key.starts_with("critic_") || key.starts_with("aux_")
}

pub(crate) fn take_tensor(
    store: &mut MetalWeightStore,
    name: &str,
    expected_shape: &[usize],
) -> Result<SharedBuffer, MetalError> {
    let t = store
        .tensors
        .remove(name)
        .ok_or_else(|| MetalError::Safetensors(format!("missing weight tensor `{name}`")))?;
    if t.shape != expected_shape {
        return Err(MetalError::InvalidDimensions(format!(
            "weight `{name}` shape mismatch: got {:?}, expected {expected_shape:?}",
            t.shape
        )));
    }
    Ok(t.buffer)
}

pub(crate) fn take_tensor_any_rows(
    store: &mut MetalWeightStore,
    name: &str,
    expected_cols: usize,
) -> Result<(usize, SharedBuffer), MetalError> {
    let t = store
        .tensors
        .remove(name)
        .ok_or_else(|| MetalError::Safetensors(format!("missing weight tensor `{name}`")))?;
    if t.shape.len() != 2 || t.shape[1] != expected_cols {
        return Err(MetalError::InvalidDimensions(format!(
            "weight `{name}` shape mismatch: got {:?}, expected [*, {expected_cols}]",
            t.shape
        )));
    }
    Ok((t.shape[0], t.buffer))
}

pub(crate) fn pad_f16_rows(
    engine: &MetalEngine,
    src: &SharedBuffer,
    rows: usize,
    src_cols: usize,
    dst_cols: usize,
) -> Result<SharedBuffer, MetalError> {
    let mut dst = engine.alloc_shared(rows * dst_cols * 2)?;
    let src_bytes = src.as_bytes();
    let dst_bytes = dst.as_bytes_mut();
    dst_bytes.fill(0);
    let src_row_bytes = src_cols * 2;
    let dst_row_bytes = dst_cols * 2;
    for r in 0..rows {
        let s0 = r * src_row_bytes;
        let d0 = r * dst_row_bytes;
        dst_bytes[d0..d0 + src_row_bytes].copy_from_slice(&src_bytes[s0..s0 + src_row_bytes]);
    }
    Ok(dst)
}

pub(crate) fn concat_buffers(
    engine: &MetalEngine,
    parts: &[&SharedBuffer],
) -> Result<SharedBuffer, MetalError> {
    let total_bytes: usize = parts.iter().map(|b| b.len_bytes()).sum();
    let mut dst = engine.alloc_shared(total_bytes)?;
    let dst_bytes = dst.as_bytes_mut();
    let mut off = 0usize;
    for p in parts {
        let len = p.len_bytes();
        dst_bytes[off..off + len].copy_from_slice(p.as_bytes());
        off += len;
    }
    Ok(dst)
}

fn required_arena_bytes(meta: &CheckpointMetadata, max_batch: usize) -> usize {
    let b = max_batch.max(1);
    let d = meta.d_model;
    let h = meta.heads;
    let d_ff = if meta.relu_sq {
        d * meta.ffn_mult
    } else {
        d * 2
    };
    let ff_inter = if meta.relu_sq { d_ff } else { d_ff * 2 };
    let align = |n: usize| (n + ARENA_ALIGN_BYTES - 1) & !(ARENA_ALIGN_BYTES - 1);

    let f32_bytes = align(b * ACTOR_OBS_DIM * 4)
        + align(b * NUM_ENTITY_TOKENS * 4)
        + align(b * CHAR_EQUIP_SLOTS * 4)
        + align(b * ACTION_SPACE_SIZE * 4)
        + align(b * PRIVILEGED_DIM * 4)
        + align(b * ACTION_SPACE_SIZE * 4)
        + align(b * 4)
        + align(b * PRIVILEGED_DIM * 4)
        + align(b * 4);

    let f16_bytes = align(b * GLOBAL_FEAT_DIM * 2)
        + align(b * NUM_ENTITY_TOKENS * TOKEN_IN_PADDED_DIM * 2)
        + align(b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM * 2)
        + align(b * REGISTER_TOK_IDX * 2)
        + align(b * CONTEXT_TOKENS * 2)
        + align(b * MY_HANDS_LEN * 5 * 2)
        + align(b * d * 2) * 2 // g_lin, g_proj
        + align(b * NUM_ENTITY_TOKENS * d * 2) * 2 // tok_lin, e_tok_raw
        + align(b * TOTAL_CHARS_LEN * d * 2) // char_eq_proj
        + align(b * CORE_TOKENS * d * 2) * 2 // core_a, core_b
        + align(b * CONTEXT_TOKENS * d * 2) * 2 // ctx_tok, ctx_norm
        + align(b * PTR_CTX_LEN * d * 2) * 2 // ptr_ctx_raw, ptr_ctx
        + align(b * CONTEXT_TOKENS * 2 * d * 2) // cross_kv_out
        + align(b * CORE_TOKENS * d * 2) // h_norm
        + align(b * CORE_TOKENS * 3 * d * 2) // qkv_buf
        + align(b * CORE_TOKENS * h * 2) // gate_buf
        + align(b * CORE_TOKENS * d * 2) // attn_out
        + align(b * CORE_TOKENS * ff_inter * 2) // ff_buf1
        + align(b * CORE_TOKENS * d_ff * 2) // ff_buf2
        + align(b * 3 * d * 2) // ctx_in
        + align(b * d * 2) * 5 // ctx_a, ctx_b, ctx_h3_alt, head_tmp1, head_tmp2
        + align(b * (d + PRIVILEGED_DIM) * 2) // critic_in
        + align(b * 2 * d * 2) // h3_tmp
        + align(b * MY_HANDS_LEN * PTR_DIM * 2) // q_card
        + align(b * 20 * PTR_DIM * 2) // k_banks
        + align(b * PTR_DIM * 2) // sel_q
        + align(b * 5 * PTR_DIM * 2) // sel_k
        + align(b * MY_HANDS_LEN * 5 * 2); // play_5bank

    // Add 4 MiB headroom
    f32_bytes + f16_bytes + 4 * 1024 * 1024
}

/// Output of a `MetalRetaimV6` forward pass alongside hardware GPU and host wall timings.
pub struct MetalForwardResult {
    pub log_probs: Vec<f32>,
    pub p_win: Vec<f32>,
    pub belief: Option<Vec<f32>>,
    pub oracle_win: Option<Vec<f32>>,
    pub timing: BatchTiming,
}

/// End-to-end native Apple Silicon Metal `RetaimNet` v6.0-final inference model.
pub struct MetalRetaimV6 {
    engine: MetalEngine,
    metadata: CheckpointMetadata,
    weights: V6Weights,
}

impl MetalRetaimV6 {
    /// Load any fail-closed validated PyTorch `.safetensors` `RetaimNet` v6 checkpoint directly
    /// onto Apple Silicon Metal Unified Memory (`FP16` weights + `FP32` output heads).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, MetalError> {
        let mapped = MappedCheckpoint::open(path)?;
        Self::from_mapped(&mapped)
    }

    /// Construct a `MetalRetaimV6` directly from an already-opened [`MappedCheckpoint`].
    pub(crate) fn from_mapped(mapped: &MappedCheckpoint) -> Result<Self, MetalError> {
        let meta = mapped.metadata().clone();
        if meta.is_v7() || meta.is_v9() {
            return Err(MetalError::MetadataValidation(format!(
                "MetalRetaimV6 cannot load v7/v9 checkpoint (`arch={}`); use MetalRetaimV7/MetalRetaimV9 or MetalBatchEvaluator::from_file",
                meta.arch
            )));
        }

        let d = meta.d_model;
        let h = meta.heads;
        let d_head = d / h;
        if !d.is_multiple_of(4) || d_head == 0 || d_head > 64 {
            return Err(MetalError::InvalidDimensions(format!(
                "MetalRetaimV6 requires d_model % 4 == 0 and 1 <= d_head <= 64 (got d={d}, h={h}, d_head={d_head})"
            )));
        }

        let arena_bytes = required_arena_bytes(&meta, MAX_METAL_BATCH);
        let engine = MetalEngine::with_arena_bytes(arena_bytes)?;
        let mut store = mapped.upload_all_to_metal(&engine, WeightDType::F16)?;

        // Upload static vocab LUTs from `retaim-core`.
        let dense_lut_i32 = build_dense_to_vocab_lut();
        let dense_to_vocab = engine.upload_i32(&dense_lut_i32)?;

        let static_sem_f32 = build_static_sem_table();
        let static_sem_f16: Vec<f16> = static_sem_f32.into_iter().map(f16::from_f32).collect();
        let static_sem = engine.upload_f16(&static_sem_f16)?;

        let (vocab_size, id_emb_w) = take_tensor_any_rows(&mut store, "id_emb.weight", EMB_DIM)?;
        let equip_slot_emb_w = take_tensor(&mut store, "equip_slot_emb.weight", &[4, EMB_DIM])?;
        let char_equip_fc_w =
            take_tensor(&mut store, "char_equip_fc.weight", &[d, CHAR_EQUIP_IN_DIM])?;
        let global_fc_w = take_tensor(&mut store, "global_fc.weight", &[d, GLOBAL_FEAT_DIM])?;
        let global_fc_b = take_tensor(&mut store, "global_fc.bias", &[d])?;
        let token_fc_raw = take_tensor(&mut store, "token_fc.weight", &[d, TOKEN_IN_DIM])?;
        let token_fc_w_padded =
            pad_f16_rows(&engine, &token_fc_raw, d, TOKEN_IN_DIM, TOKEN_IN_PADDED_DIM)?;
        let core_pos_emb_w = take_tensor(&mut store, "core_pos_emb.weight", &[CORE_TOKENS, d])?;
        let ctx_pos_emb_w = take_tensor(&mut store, "ctx_pos_emb.weight", &[CONTEXT_TOKENS, d])?;
        let cross_kv_w = take_tensor(&mut store, "cross_kv.weight", &[2 * d, d])?;

        let mut blocks = Vec::with_capacity(meta.layers);
        for i in 0..meta.layers {
            let (has_cross, has_self) = layer_schedule(i, meta.layers);
            let cross = if has_cross {
                Some(CrossAttnWeights {
                    cross_q: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.cross_q.weight"),
                        &[d, d],
                    )?,
                    cross_gate: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.cross_gate.weight"),
                        &[h, d],
                    )?,
                    cross_o: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.cross_o.weight"),
                        &[d, d],
                    )?,
                })
            } else {
                None
            };
            let self_attn = if has_self {
                Some(SelfAttnWeights {
                    qkv: take_tensor(&mut store, &format!("blocks.{i}.qkv.weight"), &[3 * d, d])?,
                    self_gate: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.self_gate.weight"),
                        &[h, d],
                    )?,
                    o_proj: take_tensor(&mut store, &format!("blocks.{i}.o_proj.weight"), &[d, d])?,
                })
            } else {
                None
            };
            let ffn = if meta.relu_sq {
                let d_ff = d * meta.ffn_mult;
                FfnWeights::ReLuSq {
                    fc1: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.relu_fc1.weight"),
                        &[d_ff, d],
                    )?,
                    fc2: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.relu_fc2.weight"),
                        &[d, d_ff],
                    )?,
                    d_ff,
                }
            } else {
                let d_ff = d * 2;
                FfnWeights::SwiGlu {
                    gate_up: take_tensor(
                        &mut store,
                        &format!("blocks.{i}.gate_up.weight"),
                        &[2 * d_ff, d],
                    )?,
                    down: take_tensor(&mut store, &format!("blocks.{i}.down.weight"), &[d, d_ff])?,
                    d_ff,
                }
            };
            blocks.push(HybridBlockWeights {
                cross,
                self_attn,
                ffn,
            });
        }

        let ptr_ctx_q_w = take_tensor(&mut store, "ptr_ctx_q.weight", &[d, d])?;
        let ptr_ctx_gate_w = take_tensor(&mut store, "ptr_ctx_gate.weight", &[h, d])?;
        let ptr_ctx_o_w = take_tensor(&mut store, "ptr_ctx_o.weight", &[d, d])?;
        let ctx_fc_w = take_tensor(&mut store, "ctx_fc.weight", &[d, 3 * d])?;
        let ctx_fc_b = take_tensor(&mut store, "ctx_fc.bias", &[d])?;

        let mut actor_h3 = Vec::with_capacity(meta.actor_h3_blocks);
        for i in 0..meta.actor_h3_blocks {
            actor_h3.push(ResReLuSqWeights {
                fc1: take_tensor(&mut store, &format!("actor_h3.{i}.fc1.weight"), &[2 * d, d])?,
                fc2: take_tensor(&mut store, &format!("actor_h3.{i}.fc2.weight"), &[d, 2 * d])?,
            });
        }

        // Pack the 8 pointer [32, D] matrices into one contiguous buffer for `policy_ptr_proj32_f16`.
        let ptr_card_q = take_tensor(&mut store, "ptr_card_q.weight", &[PTR_DIM, d])?;
        let ptr_my_char_k = take_tensor(&mut store, "ptr_my_char_k.weight", &[PTR_DIM, d])?;
        let ptr_opp_char_k = take_tensor(&mut store, "ptr_opp_char_k.weight", &[PTR_DIM, d])?;
        let ptr_my_supp_k = take_tensor(&mut store, "ptr_my_supp_k.weight", &[PTR_DIM, d])?;
        let ptr_my_summ_k = take_tensor(&mut store, "ptr_my_summ_k.weight", &[PTR_DIM, d])?;
        let ptr_opp_summ_k = take_tensor(&mut store, "ptr_opp_summ_k.weight", &[PTR_DIM, d])?;
        let ptr_select_q = take_tensor(&mut store, "ptr_select_q.weight", &[PTR_DIM, d])?;
        let ptr_select_k = take_tensor(&mut store, "ptr_select_k.weight", &[PTR_DIM, d])?;
        let ptr32_w = concat_buffers(
            &engine,
            &[
                &ptr_card_q,
                &ptr_my_char_k,
                &ptr_opp_char_k,
                &ptr_my_supp_k,
                &ptr_my_summ_k,
                &ptr_opp_summ_k,
                &ptr_select_q,
                &ptr_select_k,
            ],
        )?;

        // Pack the scalar policy heads [28, D] into one contiguous buffer for `policy_assemble_log_softmax_f32`.
        let ptr_switch = take_tensor(&mut store, "ptr_switch.weight", &[1, d])?;
        let ptr_skill = take_tensor(&mut store, "ptr_skill.weight", &[1, d])?;
        let ptr_hand_scalars = take_tensor(&mut store, "ptr_hand_scalars.weight", &[2, d])?;
        let ptr_mulligan = take_tensor(&mut store, "ptr_mulligan.weight", &[1, d])?;
        let head_meta_w = take_tensor(&mut store, "head_meta.weight", &[HEAD_META_DIM, d])?;
        let head_meta_b = take_tensor(&mut store, "head_meta.bias", &[HEAD_META_DIM])?;
        let policy_scalar_w = concat_buffers(
            &engine,
            &[
                &ptr_switch,
                &ptr_skill,
                &ptr_hand_scalars,
                &ptr_mulligan,
                &head_meta_w,
            ],
        )?;

        let d_pwin = (d / 2).max(1);
        let pwin_fc1_w = take_tensor(&mut store, "pwin_fc1.weight", &[d_pwin, d])?;
        let pwin_fc1_b = take_tensor(&mut store, "pwin_fc1.bias", &[d_pwin])?;
        let pwin_fc2_w = take_tensor(&mut store, "pwin_fc2.weight", &[1, d_pwin])?;
        let pwin_fc2_b = take_tensor(&mut store, "pwin_fc2.bias", &[1])?;

        let belief_fc1_w = take_tensor(&mut store, "belief_fc1.weight", &[d, d])?;
        let belief_fc1_b = take_tensor(&mut store, "belief_fc1.bias", &[d])?;
        let belief_fc2_w = take_tensor(&mut store, "belief_fc2.weight", &[PRIVILEGED_DIM, d])?;
        let belief_fc2_b = take_tensor(&mut store, "belief_fc2.bias", &[PRIVILEGED_DIM])?;

        let oracle = if store.tensors.contains_key("critic_fc1.weight") {
            let critic_fc1_w =
                take_tensor(&mut store, "critic_fc1.weight", &[d, d + PRIVILEGED_DIM])?;
            let critic_fc1_b = take_tensor(&mut store, "critic_fc1.bias", &[d])?;
            let mut critic_h3 = Vec::with_capacity(meta.critic_h3_blocks);
            for i in 0..meta.critic_h3_blocks {
                critic_h3.push(ResReLuSqWeights {
                    fc1: take_tensor(
                        &mut store,
                        &format!("critic_h3.{i}.fc1.weight"),
                        &[2 * d, d],
                    )?,
                    fc2: take_tensor(
                        &mut store,
                        &format!("critic_h3.{i}.fc2.weight"),
                        &[d, 2 * d],
                    )?,
                });
            }
            let critic_win_w = take_tensor(&mut store, "critic_win.weight", &[1, d])?;
            let critic_win_b = take_tensor(&mut store, "critic_win.bias", &[1])?;
            Some(OracleCriticWeights {
                critic_fc1_w,
                critic_fc1_b,
                critic_h3,
                critic_win_w,
                critic_win_b,
            })
        } else {
            None
        };

        let mut unexpected: Vec<String> = store
            .tensors
            .keys()
            .filter(|k| !is_v6_metal_allowed_unused_key(k))
            .cloned()
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            return Err(MetalError::InvalidDimensions(format!(
                "safetensors v6 unexpected unused tensors: {unexpected:?}"
            )));
        }

        Ok(Self {
            engine,
            metadata: meta,
            weights: V6Weights {
                vocab_size,
                d_pwin,
                dense_to_vocab,
                static_sem,
                id_emb_w,
                equip_slot_emb_w,
                char_equip_fc_w,
                global_fc_w,
                global_fc_b,
                token_fc_w_padded,
                core_pos_emb_w,
                ctx_pos_emb_w,
                cross_kv_w,
                blocks,
                ptr_ctx_q_w,
                ptr_ctx_gate_w,
                ptr_ctx_o_w,
                ctx_fc_w,
                ctx_fc_b,
                actor_h3,
                ptr32_w,
                policy_scalar_w,
                head_meta_b,
                pwin_fc1_w,
                pwin_fc1_b,
                pwin_fc2_w,
                pwin_fc2_b,
                belief_fc1_w,
                belief_fc1_b,
                belief_fc2_w,
                belief_fc2_b,
                oracle,
            },
        })
    }

    #[inline]
    pub fn metadata(&self) -> &CheckpointMetadata {
        &self.metadata
    }

    #[inline]
    pub fn device_name(&self) -> String {
        self.engine.device_name()
    }

    /// Run `forward_search` returning `(log_probs [bsz*122], p_win [bsz])`.
    pub fn forward_search(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.forward_chunked(
            ForwardMode::Search,
            actor_obs,
            token_ids,
            char_equip_ids,
            None,
            action_mask,
            bsz,
        )
    }

    /// Run `forward_search_with_belief` returning `(log_probs [bsz*122], p_win [bsz], belief [bsz*64])`.
    pub fn forward_search_with_belief(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.forward_chunked(
            ForwardMode::SearchWithBelief,
            actor_obs,
            token_ids,
            char_equip_ids,
            None,
            action_mask,
            bsz,
        )
    }

    /// Run `forward_search_with_oracle` returning `(log_probs [bsz*122], p_win [bsz], oracle_win [bsz])`.
    pub fn forward_search_with_oracle(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        critic_priv: &[f32],
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.forward_chunked(
            ForwardMode::SearchWithOracle,
            actor_obs,
            token_ids,
            char_equip_ids,
            Some(critic_priv),
            action_mask,
            bsz,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunked(
        &mut self,
        mode: ForwardMode,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        critic_priv: Option<&[f32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        if bsz == 0 {
            return Ok(MetalForwardResult {
                log_probs: Vec::new(),
                p_win: Vec::new(),
                belief: (mode == ForwardMode::SearchWithBelief).then(Vec::new),
                oracle_win: (mode == ForwardMode::SearchWithOracle).then(Vec::new),
                timing: BatchTiming::default(),
            });
        }
        if actor_obs.len() != bsz * ACTOR_OBS_DIM
            || token_ids.len() != bsz * NUM_ENTITY_TOKENS
            || char_equip_ids.len() != bsz * CHAR_EQUIP_SLOTS
            || action_mask.len() != bsz * ACTION_SPACE_SIZE
        {
            return Err(MetalError::InvalidDimensions(format!(
                "input slice lengths mismatch for bsz={bsz}: obs={} tok={} eq={} mask={}",
                actor_obs.len(),
                token_ids.len(),
                char_equip_ids.len(),
                action_mask.len()
            )));
        }
        if let Some(pv) = critic_priv
            && pv.len() != bsz * PRIVILEGED_DIM
        {
            return Err(MetalError::InvalidDimensions(format!(
                "critic_priv len {} != bsz * {} ({})",
                pv.len(),
                PRIVILEGED_DIM,
                bsz * PRIVILEGED_DIM
            )));
        }

        if bsz <= MAX_METAL_BATCH {
            return self.forward_single_cmdbuf(
                mode,
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
                bsz,
            );
        }

        let mut all_lp = Vec::with_capacity(bsz * ACTION_SPACE_SIZE);
        let mut all_pwin = Vec::with_capacity(bsz);
        let mut all_belief = (mode == ForwardMode::SearchWithBelief)
            .then(|| Vec::with_capacity(bsz * PRIVILEGED_DIM));
        let mut all_owin = (mode == ForwardMode::SearchWithOracle).then(|| Vec::with_capacity(bsz));
        let mut total_timing = BatchTiming::default();

        let mut start = 0usize;
        while start < bsz {
            let end = (start + MAX_METAL_BATCH).min(bsz);
            let sub = end - start;
            let pv_sub = critic_priv.map(|pv| &pv[start * PRIVILEGED_DIM..end * PRIVILEGED_DIM]);
            let res = self.forward_single_cmdbuf(
                mode,
                &actor_obs[start * ACTOR_OBS_DIM..end * ACTOR_OBS_DIM],
                &token_ids[start * NUM_ENTITY_TOKENS..end * NUM_ENTITY_TOKENS],
                &char_equip_ids[start * CHAR_EQUIP_SLOTS..end * CHAR_EQUIP_SLOTS],
                pv_sub,
                &action_mask[start * ACTION_SPACE_SIZE..end * ACTION_SPACE_SIZE],
                sub,
            )?;
            all_lp.extend_from_slice(&res.log_probs);
            all_pwin.extend_from_slice(&res.p_win);
            if let (Some(dst), Some(src)) = (all_belief.as_mut(), res.belief.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (all_owin.as_mut(), res.oracle_win.as_ref()) {
                dst.extend_from_slice(src);
            }
            total_timing.gpu_ms += res.timing.gpu_ms;
            total_timing.wall_ms += res.timing.wall_ms;
            total_timing.dispatches += res.timing.dispatches;
            start = end;
        }

        Ok(MetalForwardResult {
            log_probs: all_lp,
            p_win: all_pwin,
            belief: all_belief,
            oracle_win: all_owin,
            timing: total_timing,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_single_cmdbuf(
        &mut self,
        mode: ForwardMode,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        critic_priv: Option<&[f32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        if mode == ForwardMode::SearchWithOracle && self.weights.oracle.is_none() {
            return Err(MetalError::Safetensors(
                "checkpoint does not contain oracle critic weights".into(),
            ));
        }

        let b = bsz as u32;
        let d = self.metadata.d_model;
        let d_u32 = d as u32;
        let h = self.metadata.heads;
        let h_u32 = h as u32;
        let d_head = (d / h) as u32;
        let d_pwin = self.weights.d_pwin;
        let d_ff_max = if self.metadata.relu_sq {
            d * self.metadata.ffn_mult
        } else {
            d * 2
        };
        let ff_buf1_cols = if self.metadata.relu_sq {
            d_ff_max
        } else {
            d_ff_max * 2
        };

        // 1. Reset bump arena & stage host inputs directly into Unified Memory (zero allocations).
        let (
            in_obs,
            in_tok,
            in_eq,
            in_mask,
            in_priv,
            g_feat,
            t_in,
            char_eq_in,
            core_live,
            ctx_bias,
            hand_bank_oh,
            g_lin,
            g_proj,
            tok_lin,
            e_tok_raw,
            char_eq_proj,
            core_a,
            core_b,
            ctx_tok,
            ctx_norm,
            ptr_ctx_raw,
            ptr_ctx,
            cross_kv_out,
            h_norm,
            qkv_buf,
            gate_buf,
            attn_out,
            ff_buf1,
            ff_buf2,
            ctx_in,
            ctx_a,
            ctx_b,
            h3_tmp,
            head_tmp1,
            head_tmp2,
            ctx_h3_alt,
            critic_in,
            q_card,
            k_banks,
            sel_q,
            sel_k,
            play_5bank,
            out_lp,
            out_pwin,
            out_belief,
            out_owin,
        ) = {
            let arena = self.engine.arena_mut();
            arena.reset();

            let in_obs = arena.alloc_f32(bsz * ACTOR_OBS_DIM)?;
            let in_tok = arena.alloc_i32(bsz * NUM_ENTITY_TOKENS)?;
            let in_eq = arena.alloc_i32(bsz * CHAR_EQUIP_SLOTS)?;
            let in_mask = arena.alloc_f32(bsz * ACTION_SPACE_SIZE)?;
            let in_priv = if mode == ForwardMode::SearchWithOracle {
                Some(arena.alloc_f32(bsz * PRIVILEGED_DIM)?)
            } else {
                None
            };

            arena.write_f32(in_obs, actor_obs)?;
            arena.write_i32(in_tok, token_ids)?;
            arena.write_i32(in_eq, char_equip_ids)?;
            arena.write_f32(in_mask, action_mask)?;
            if let (Some(sl), Some(pv)) = (in_priv, critic_priv) {
                arena.write_f32(sl, pv)?;
            }

            let g_feat = arena.alloc_f16(bsz * GLOBAL_FEAT_DIM)?;
            let t_in = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * TOKEN_IN_PADDED_DIM)?;
            let char_eq_in = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM)?;
            let core_live = arena.alloc_f16(bsz * REGISTER_TOK_IDX)?;
            let ctx_bias = arena.alloc_f16(bsz * CONTEXT_TOKENS)?;
            let hand_bank_oh = arena.alloc_f16(bsz * MY_HANDS_LEN * 5)?;

            let g_lin = arena.alloc_f16(bsz * d)?;
            let g_proj = arena.alloc_f16(bsz * d)?;
            let tok_lin = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * d)?;
            let e_tok_raw = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * d)?;
            let char_eq_proj = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;

            let core_a = arena.alloc_f16(bsz * CORE_TOKENS * d)?;
            let core_b = arena.alloc_f16(bsz * CORE_TOKENS * d)?;
            let ctx_tok = arena.alloc_f16(bsz * CONTEXT_TOKENS * d)?;
            let ctx_norm = arena.alloc_f16(bsz * CONTEXT_TOKENS * d)?;
            let ptr_ctx_raw = arena.alloc_f16(bsz * PTR_CTX_LEN * d)?;
            let ptr_ctx = arena.alloc_f16(bsz * PTR_CTX_LEN * d)?;
            let cross_kv_out = arena.alloc_f16(bsz * CONTEXT_TOKENS * 2 * d)?;

            let h_norm = arena.alloc_f16(bsz * CORE_TOKENS * d)?;
            let qkv_buf = arena.alloc_f16(bsz * CORE_TOKENS * 3 * d)?;
            let gate_buf = arena.alloc_f16(bsz * CORE_TOKENS * h)?;
            let attn_out = arena.alloc_f16(bsz * CORE_TOKENS * d)?;
            let ff_buf1 = arena.alloc_f16(bsz * CORE_TOKENS * ff_buf1_cols)?;
            let ff_buf2 = arena.alloc_f16(bsz * CORE_TOKENS * d_ff_max)?;

            let ctx_in = arena.alloc_f16(bsz * 3 * d)?;
            let ctx_a = arena.alloc_f16(bsz * d)?;
            let ctx_b = arena.alloc_f16(bsz * d)?;
            let h3_tmp = arena.alloc_f16(bsz * 2 * d)?;
            let head_tmp1 = arena.alloc_f16(bsz * d)?;
            let head_tmp2 = arena.alloc_f16(bsz * d)?;
            let ctx_h3_alt = arena.alloc_f16(bsz * d)?;
            let critic_in = arena.alloc_f16(bsz * (d + PRIVILEGED_DIM))?;

            let q_card = arena.alloc_f16(bsz * MY_HANDS_LEN * PTR_DIM)?;
            let k_banks = arena.alloc_f16(bsz * 20 * PTR_DIM)?;
            let sel_q = arena.alloc_f16(bsz * PTR_DIM)?;
            let sel_k = arena.alloc_f16(bsz * 5 * PTR_DIM)?;
            let play_5bank = arena.alloc_f16(bsz * MY_HANDS_LEN * 5)?;

            let out_lp = arena.alloc_f32(bsz * ACTION_SPACE_SIZE)?;
            let out_pwin = arena.alloc_f32(bsz)?;
            let out_belief = if mode == ForwardMode::SearchWithBelief {
                Some(arena.alloc_f32(bsz * PRIVILEGED_DIM)?)
            } else {
                None
            };
            let out_owin = if mode == ForwardMode::SearchWithOracle {
                Some(arena.alloc_f32(bsz)?)
            } else {
                None
            };

            (
                in_obs,
                in_tok,
                in_eq,
                in_mask,
                in_priv,
                g_feat,
                t_in,
                char_eq_in,
                core_live,
                ctx_bias,
                hand_bank_oh,
                g_lin,
                g_proj,
                tok_lin,
                e_tok_raw,
                char_eq_proj,
                core_a,
                core_b,
                ctx_tok,
                ctx_norm,
                ptr_ctx_raw,
                ptr_ctx,
                cross_kv_out,
                h_norm,
                qkv_buf,
                gate_buf,
                attn_out,
                ff_buf1,
                ff_buf2,
                ctx_in,
                ctx_a,
                ctx_b,
                h3_tmp,
                head_tmp1,
                head_tmp2,
                ctx_h3_alt,
                critic_in,
                q_card,
                k_banks,
                sel_q,
                sel_k,
                play_5bank,
                out_lp,
                out_pwin,
                out_belief,
                out_owin,
            )
        };

        // 2. Encode the ENTIRE forward pass into ONE single Metal command buffer.
        let arena = self.engine.arena();
        let w = &self.weights;
        let ptr_scale = (PTR_DIM as f32).sqrt().recip();
        let d_bytes = d * 2;

        let timing = self.engine.encode_batch_timed(|batch| {
            // --- Stage 1: Input packing & embedding lookups ---
            batch.pack_tokens_f16(
                arena.view(in_obs),
                arena.view(in_tok),
                w.dense_to_vocab.view(),
                w.id_emb_w.view(),
                w.static_sem.view(),
                arena.view(t_in),
                arena.view(core_live),
                arena.view(ctx_bias),
                arena.view(hand_bank_oh),
                b,
                DENSE_VOCAB_SIZE as u32,
                w.vocab_size.min(VOCAB_SIZE) as u32,
                TOKEN_IN_PADDED_DIM as u32,
            )?;
            batch.pack_global_and_equip_f16(
                arena.view(in_obs),
                arena.view(in_eq),
                w.dense_to_vocab.view(),
                w.id_emb_w.view(),
                w.equip_slot_emb_w.view(),
                w.static_sem.view(),
                arena.view(g_feat),
                arena.view(char_eq_in),
                b,
                DENSE_VOCAB_SIZE as u32,
                w.vocab_size.min(VOCAB_SIZE) as u32,
            )?;

            // --- Stage 2: Input projections + SiLU(RMSNorm) + Core/Context split ---
            batch.gemm_f16(
                arena.view(g_feat),
                w.global_fc_w.view(),
                Some(w.global_fc_b.view()),
                None,
                arena.view(g_lin),
                GemmConfig {
                    m: b,
                    n: d_u32,
                    k: GLOBAL_FEAT_DIM as u32,
                    has_bias: true,
                    has_residual: false,
                    apply_relu_sq: false,
                },
            )?;
            batch.rmsnorm_f16(
                arena.view(g_lin),
                None,
                None,
                arena.view(g_proj),
                None,
                RmsNormConfig {
                    apply_silu: true,
                    ..RmsNormConfig::new(b, d_u32)
                },
            )?;

            batch.gemm_f16(
                arena.view(t_in),
                w.token_fc_w_padded.view(),
                None,
                None,
                arena.view(tok_lin),
                GemmConfig::new(
                    b * NUM_ENTITY_TOKENS as u32,
                    d_u32,
                    TOKEN_IN_PADDED_DIM as u32,
                ),
            )?;
            batch.rmsnorm_f16(
                arena.view(tok_lin),
                None,
                None,
                arena.view(e_tok_raw),
                None,
                RmsNormConfig {
                    apply_silu: true,
                    ..RmsNormConfig::new(b * NUM_ENTITY_TOKENS as u32, d_u32)
                },
            )?;

            batch.gemm_f16(
                arena.view(char_eq_in),
                w.char_equip_fc_w.view(),
                None,
                None,
                arena.view(char_eq_proj),
                GemmConfig::new(b * TOTAL_CHARS_LEN as u32, d_u32, CHAR_EQUIP_IN_DIM as u32),
            )?;

            batch.split_fuse_core_ctx_f16(
                arena.view(e_tok_raw),
                arena.view(char_eq_proj),
                arena.view(g_proj),
                w.core_pos_emb_w.view(),
                w.ctx_pos_emb_w.view(),
                arena.view(core_a),
                arena.view(ctx_tok),
                arena.view(ptr_ctx_raw),
                b,
                d_u32,
            )?;

            // --- Stage 3: Shared Context 64 K/V projection ---
            batch.rmsnorm_f16(
                arena.view(ctx_tok),
                None,
                None,
                arena.view(ctx_norm),
                None,
                RmsNormConfig::new(b * CONTEXT_TOKENS as u32, d_u32),
            )?;
            batch.gemm_f16(
                arena.view(ctx_norm),
                w.cross_kv_w.view(),
                None,
                None,
                arena.view(cross_kv_out),
                GemmConfig::new(b * CONTEXT_TOKENS as u32, 2 * d_u32, d_u32),
            )?;

            let k_ctx_view = arena.subview(cross_kv_out, 0);
            let v_ctx_view = arena.subview(cross_kv_out, d_bytes);

            // --- Stage 4: L Alt-A1-Fixed HybridBlocks on Core 32 ---
            let mut cur_core = core_a;
            let mut nxt_core = core_b;
            let core_rows = b * CORE_TOKENS as u32;

            for blk in &w.blocks {
                // 4a. Core -> Context Cross-Attention (32 x 64)
                if let Some(ref ca) = blk.cross {
                    batch.rmsnorm_f16(
                        arena.view(cur_core),
                        None,
                        None,
                        arena.view(h_norm),
                        None,
                        RmsNormConfig::new(core_rows, d_u32),
                    )?;
                    // Reuse `qkv_buf` first `[B*32, D]` for `q_c`
                    batch.gemm_f16(
                        arena.view(h_norm),
                        ca.cross_q.view(),
                        None,
                        None,
                        arena.view(qkv_buf),
                        GemmConfig::new(core_rows, d_u32, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(h_norm),
                        ca.cross_gate.view(),
                        None,
                        None,
                        arena.view(gate_buf),
                        GemmConfig::new(core_rows, h_u32, d_u32),
                    )?;
                    batch.sdpa_qknorm_f16(
                        arena.view(qkv_buf),
                        k_ctx_view,
                        v_ctx_view,
                        Some(arena.view(ctx_bias)),
                        Some(arena.view(gate_buf)),
                        arena.view(attn_out),
                        SdpaConfig {
                            batch: b,
                            seq_q: CORE_TOKENS as u32,
                            seq_k: CONTEXT_TOKENS as u32,
                            n_heads: h_u32,
                            d_head,
                            q_row_stride: d_u32,
                            k_row_stride: 2 * d_u32,
                            v_row_stride: 2 * d_u32,
                            o_row_stride: d_u32,
                            scale: (d_head as f32).sqrt().recip(),
                            eps: 1e-5,
                            apply_qk_norm: true,
                            mask_mode: SdpaMaskMode::Mask1D,
                            apply_qwen_gate: true,
                        },
                    )?;
                    batch.gemm_f16(
                        arena.view(attn_out),
                        ca.cross_o.view(),
                        None,
                        Some(arena.view(cur_core)),
                        arena.view(nxt_core),
                        GemmConfig {
                            m: core_rows,
                            n: d_u32,
                            k: d_u32,
                            has_bias: false,
                            has_residual: true,
                            apply_relu_sq: false,
                        },
                    )?;
                    std::mem::swap(&mut cur_core, &mut nxt_core);
                }

                // 4b. Core Self-Attention (32 x 32)
                if let Some(ref sa) = blk.self_attn {
                    batch.rmsnorm_f16(
                        arena.view(cur_core),
                        None,
                        None,
                        arena.view(h_norm),
                        None,
                        RmsNormConfig::new(core_rows, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(h_norm),
                        sa.qkv.view(),
                        None,
                        None,
                        arena.view(qkv_buf),
                        GemmConfig::new(core_rows, 3 * d_u32, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(h_norm),
                        sa.self_gate.view(),
                        None,
                        None,
                        arena.view(gate_buf),
                        GemmConfig::new(core_rows, h_u32, d_u32),
                    )?;
                    batch.sdpa_qknorm_f16(
                        arena.subview(qkv_buf, 0),
                        arena.subview(qkv_buf, d_bytes),
                        arena.subview(qkv_buf, 2 * d_bytes),
                        None,
                        Some(arena.view(gate_buf)),
                        arena.view(attn_out),
                        SdpaConfig {
                            batch: b,
                            seq_q: CORE_TOKENS as u32,
                            seq_k: CORE_TOKENS as u32,
                            n_heads: h_u32,
                            d_head,
                            q_row_stride: 3 * d_u32,
                            k_row_stride: 3 * d_u32,
                            v_row_stride: 3 * d_u32,
                            o_row_stride: d_u32,
                            scale: (d_head as f32).sqrt().recip(),
                            eps: 1e-5,
                            apply_qk_norm: true,
                            mask_mode: SdpaMaskMode::None,
                            apply_qwen_gate: true,
                        },
                    )?;
                    batch.gemm_f16(
                        arena.view(attn_out),
                        sa.o_proj.view(),
                        None,
                        Some(arena.view(cur_core)),
                        arena.view(nxt_core),
                        GemmConfig {
                            m: core_rows,
                            n: d_u32,
                            k: d_u32,
                            has_bias: false,
                            has_residual: true,
                            apply_relu_sq: false,
                        },
                    )?;
                    std::mem::swap(&mut cur_core, &mut nxt_core);
                }

                // 4c. Core FFN (ReLU² or SwiGLU)
                batch.rmsnorm_f16(
                    arena.view(cur_core),
                    None,
                    None,
                    arena.view(h_norm),
                    None,
                    RmsNormConfig::new(core_rows, d_u32),
                )?;
                match &blk.ffn {
                    FfnWeights::ReLuSq { fc1, fc2, d_ff } => {
                        batch.gemm_f16(
                            arena.view(h_norm),
                            fc1.view(),
                            None,
                            None,
                            arena.view(ff_buf1),
                            GemmConfig {
                                m: core_rows,
                                n: *d_ff as u32,
                                k: d_u32,
                                has_bias: false,
                                has_residual: false,
                                apply_relu_sq: true,
                            },
                        )?;
                        batch.gemm_f16(
                            arena.view(ff_buf1),
                            fc2.view(),
                            None,
                            Some(arena.view(cur_core)),
                            arena.view(nxt_core),
                            GemmConfig {
                                m: core_rows,
                                n: d_u32,
                                k: *d_ff as u32,
                                has_bias: false,
                                has_residual: true,
                                apply_relu_sq: false,
                            },
                        )?;
                    }
                    FfnWeights::SwiGlu {
                        gate_up,
                        down,
                        d_ff,
                    } => {
                        batch.gemm_f16(
                            arena.view(h_norm),
                            gate_up.view(),
                            None,
                            None,
                            arena.view(ff_buf1),
                            GemmConfig::new(core_rows, (*d_ff * 2) as u32, d_u32),
                        )?;
                        batch.swiglu_f16(
                            arena.view(ff_buf1),
                            arena.view(ff_buf2),
                            core_rows,
                            *d_ff as u32,
                        )?;
                        batch.gemm_f16(
                            arena.view(ff_buf2),
                            down.view(),
                            None,
                            Some(arena.view(cur_core)),
                            arena.view(nxt_core),
                            GemmConfig {
                                m: core_rows,
                                n: d_u32,
                                k: *d_ff as u32,
                                has_bias: false,
                                has_residual: true,
                                apply_relu_sq: false,
                            },
                        )?;
                    }
                }
                std::mem::swap(&mut cur_core, &mut nxt_core);
            }

            // --- Stage 5: Reused-KV [9]x32 pointer cross-attention ---
            // Note: `qkv_buf` still holds the last layer's QKV projection (last block always has self_attn).
            let ptr_rows = b * PTR_CTX_LEN as u32;
            batch.rmsnorm_f16(
                arena.view(ptr_ctx_raw),
                None,
                None,
                arena.view(h_norm),
                None,
                RmsNormConfig::new(ptr_rows, d_u32),
            )?;
            batch.gemm_f16(
                arena.view(h_norm),
                w.ptr_ctx_q_w.view(),
                None,
                None,
                arena.view(ff_buf1), // reuse scratch for q_p [B*9, D]
                GemmConfig::new(ptr_rows, d_u32, d_u32),
            )?;
            batch.gemm_f16(
                arena.view(h_norm),
                w.ptr_ctx_gate_w.view(),
                None,
                None,
                arena.view(gate_buf),
                GemmConfig::new(ptr_rows, h_u32, d_u32),
            )?;
            batch.sdpa_qknorm_f16(
                arena.view(ff_buf1),
                arena.subview(qkv_buf, d_bytes),
                arena.subview(qkv_buf, 2 * d_bytes),
                None,
                Some(arena.view(gate_buf)),
                arena.view(attn_out),
                SdpaConfig {
                    batch: b,
                    seq_q: PTR_CTX_LEN as u32,
                    seq_k: CORE_TOKENS as u32,
                    n_heads: h_u32,
                    d_head,
                    q_row_stride: d_u32,
                    k_row_stride: 3 * d_u32,
                    v_row_stride: 3 * d_u32,
                    o_row_stride: d_u32,
                    scale: (d_head as f32).sqrt().recip(),
                    eps: 1e-5,
                    apply_qk_norm: true,
                    mask_mode: SdpaMaskMode::None,
                    apply_qwen_gate: true,
                },
            )?;
            batch.gemm_f16(
                arena.view(attn_out),
                w.ptr_ctx_o_w.view(),
                None,
                Some(arena.view(ptr_ctx_raw)),
                arena.view(ptr_ctx),
                GemmConfig {
                    m: ptr_rows,
                    n: d_u32,
                    k: d_u32,
                    has_bias: false,
                    has_residual: true,
                    apply_relu_sq: false,
                },
            )?;

            // --- Stage 6: Context pooling (`ctx`) + optional `actor_h3` ---
            batch.pool_ctx_cat_f16(
                arena.view(cur_core),
                arena.view(core_live),
                arena.view(g_proj),
                arena.view(ctx_in),
                b,
                d_u32,
            )?;
            batch.gemm_f16(
                arena.view(ctx_in),
                w.ctx_fc_w.view(),
                Some(w.ctx_fc_b.view()),
                None,
                arena.view(head_tmp1),
                GemmConfig {
                    m: b,
                    n: d_u32,
                    k: 3 * d_u32,
                    has_bias: true,
                    has_residual: false,
                    apply_relu_sq: false,
                },
            )?;
            batch.rmsnorm_f16(
                arena.view(head_tmp1),
                None,
                None,
                arena.view(ctx_a),
                None,
                RmsNormConfig {
                    apply_silu: true,
                    ..RmsNormConfig::new(b, d_u32)
                },
            )?;

            // `ctx_raw_slice` stays immutable for the asymmetric oracle critic (`critic_fc1(cat(ctx, priv))`).
            let ctx_raw_slice = ctx_a;
            let mut ctx_h3_slice = ctx_a;
            if !w.actor_h3.is_empty() {
                let mut cur_h = ctx_a;
                let mut nxt_h = ctx_b;
                for (bi, blk) in w.actor_h3.iter().enumerate() {
                    batch.rmsnorm_f16(
                        arena.view(cur_h),
                        None,
                        None,
                        arena.view(head_tmp1),
                        None,
                        RmsNormConfig::new(b, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(head_tmp1),
                        blk.fc1.view(),
                        None,
                        None,
                        arena.view(h3_tmp),
                        GemmConfig {
                            m: b,
                            n: 2 * d_u32,
                            k: d_u32,
                            has_bias: false,
                            has_residual: false,
                            apply_relu_sq: true,
                        },
                    )?;
                    // On block 0, preserve `ctx_a` (raw ctx) by writing into `ctx_b`; subsequent blocks swap.
                    let dst = if bi == 0 {
                        ctx_b
                    } else if cur_h == ctx_b {
                        ctx_h3_alt
                    } else {
                        ctx_b
                    };
                    batch.gemm_f16(
                        arena.view(h3_tmp),
                        blk.fc2.view(),
                        None,
                        Some(arena.view(cur_h)),
                        arena.view(dst),
                        GemmConfig {
                            m: b,
                            n: d_u32,
                            k: 2 * d_u32,
                            has_bias: false,
                            has_residual: true,
                            apply_relu_sq: false,
                        },
                    )?;
                    cur_h = dst;
                    nxt_h = if dst == ctx_b { ctx_h3_alt } else { ctx_b };
                }
                let _ = nxt_h;
                ctx_h3_slice = cur_h;
            }

            // --- Stage 7: Policy head (122-action masked FP32 log_softmax) ---
            batch.policy_ptr_proj32_f16(
                arena.view(cur_core),
                arena.view(ptr_ctx),
                arena.view(ctx_h3_slice),
                w.ptr32_w.view(),
                arena.view(q_card),
                arena.view(k_banks),
                arena.view(sel_q),
                arena.view(sel_k),
                b,
                d_u32,
            )?;
            batch.pointer_5bank_f16(
                arena.view(q_card),
                arena.view(k_banks),
                arena.view(hand_bank_oh),
                None,
                arena.view(play_5bank),
                Pointer5BankConfig {
                    has_notarget: false,
                    ..Pointer5BankConfig::new(b)
                },
            )?;
            batch.policy_assemble_log_softmax_f32(
                arena.view(cur_core),
                arena.view(ctx_h3_slice),
                w.policy_scalar_w.view(),
                w.head_meta_b.view(),
                arena.view(play_5bank),
                arena.view(sel_q),
                arena.view(sel_k),
                arena.view(in_mask),
                arena.view(out_lp),
                b,
                d_u32,
                ptr_scale,
            )?;

            // --- Stage 8a: Public value head (`2 * sigmoid(p_win_logit) - 1`) ---
            batch.gemm_f16(
                arena.view(ctx_h3_slice),
                w.pwin_fc1_w.view(),
                Some(w.pwin_fc1_b.view()),
                None,
                arena.view(head_tmp1),
                GemmConfig {
                    m: b,
                    n: d_pwin as u32,
                    k: d_u32,
                    has_bias: true,
                    has_residual: false,
                    apply_relu_sq: false,
                },
            )?;
            batch.rmsnorm_f16(
                arena.view(head_tmp1),
                None,
                None,
                arena.view(head_tmp2),
                None,
                RmsNormConfig {
                    apply_silu: true,
                    ..RmsNormConfig::new(b, d_pwin as u32)
                },
            )?;
            batch.linear_f16_to_f32_head(
                arena.view(head_tmp2),
                w.pwin_fc2_w.view(),
                Some(w.pwin_fc2_b.view()),
                arena.view(out_pwin),
                b,
                1,
                d_pwin as u32,
                true,
            )?;

            // --- Stage 8b: Optional 64-dim Belief head ---
            if let Some(bel_out) = out_belief {
                batch.gemm_f16(
                    arena.view(ctx_h3_slice),
                    w.belief_fc1_w.view(),
                    Some(w.belief_fc1_b.view()),
                    None,
                    arena.view(head_tmp1),
                    GemmConfig {
                        m: b,
                        n: d_u32,
                        k: d_u32,
                        has_bias: true,
                        has_residual: false,
                        apply_relu_sq: false,
                    },
                )?;
                batch.rmsnorm_f16(
                    arena.view(head_tmp1),
                    None,
                    None,
                    arena.view(head_tmp2),
                    None,
                    RmsNormConfig {
                        apply_silu: true,
                        ..RmsNormConfig::new(b, d_u32)
                    },
                )?;
                batch.linear_f16_to_f32_head(
                    arena.view(head_tmp2),
                    w.belief_fc2_w.view(),
                    Some(w.belief_fc2_b.view()),
                    arena.view(bel_out),
                    b,
                    PRIVILEGED_DIM as u32,
                    d_u32,
                    false,
                )?;
            }

            // --- Stage 8c: Optional Asymmetric Oracle Critic (`2 * sigmoid(oracle_win_logit) - 1`) ---
            if let (Some(priv_sl), Some(owin_out), Some(oracle_w)) =
                (in_priv, out_owin, w.oracle.as_ref())
            {
                batch.concat_ctx_priv_f16(
                    arena.view(ctx_raw_slice),
                    arena.view(priv_sl),
                    arena.view(critic_in),
                    b,
                    d_u32,
                    PRIVILEGED_DIM as u32,
                )?;
                batch.gemm_f16(
                    arena.view(critic_in),
                    oracle_w.critic_fc1_w.view(),
                    Some(oracle_w.critic_fc1_b.view()),
                    None,
                    arena.view(head_tmp1),
                    GemmConfig {
                        m: b,
                        n: d_u32,
                        k: (d + PRIVILEGED_DIM) as u32,
                        has_bias: true,
                        has_residual: false,
                        apply_relu_sq: false,
                    },
                )?;
                batch.rmsnorm_f16(
                    arena.view(head_tmp1),
                    None,
                    None,
                    arena.view(head_tmp2),
                    None,
                    RmsNormConfig {
                        apply_silu: true,
                        ..RmsNormConfig::new(b, d_u32)
                    },
                )?;

                let mut v_cur = head_tmp2;
                let mut v_nxt = ctx_b;
                for blk in &oracle_w.critic_h3 {
                    batch.rmsnorm_f16(
                        arena.view(v_cur),
                        None,
                        None,
                        arena.view(head_tmp1),
                        None,
                        RmsNormConfig::new(b, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(head_tmp1),
                        blk.fc1.view(),
                        None,
                        None,
                        arena.view(h3_tmp),
                        GemmConfig {
                            m: b,
                            n: 2 * d_u32,
                            k: d_u32,
                            has_bias: false,
                            has_residual: false,
                            apply_relu_sq: true,
                        },
                    )?;
                    batch.gemm_f16(
                        arena.view(h3_tmp),
                        blk.fc2.view(),
                        None,
                        Some(arena.view(v_cur)),
                        arena.view(v_nxt),
                        GemmConfig {
                            m: b,
                            n: d_u32,
                            k: 2 * d_u32,
                            has_bias: false,
                            has_residual: true,
                            apply_relu_sq: false,
                        },
                    )?;
                    std::mem::swap(&mut v_cur, &mut v_nxt);
                }

                batch.linear_f16_to_f32_head(
                    arena.view(v_cur),
                    oracle_w.critic_win_w.view(),
                    Some(oracle_w.critic_win_b.view()),
                    arena.view(owin_out),
                    b,
                    1,
                    d_u32,
                    true,
                )?;
            }

            Ok(())
        })?;

        // 3. Zero-copy readback from Unified Memory.
        let arena = self.engine.arena();
        let log_probs = arena.read_f32(out_lp, bsz * ACTION_SPACE_SIZE)?;
        let p_win = arena.read_f32(out_pwin, bsz)?;
        let belief = match out_belief {
            Some(sl) => Some(arena.read_f32(sl, bsz * PRIVILEGED_DIM)?),
            None => None,
        };
        let oracle_win = match out_owin {
            Some(sl) => Some(arena.read_f32(sl, bsz)?),
            None => None,
        };

        Ok(MetalForwardResult {
            log_probs,
            p_win,
            belief,
            oracle_win,
            timing,
        })
    }
}

enum MetalModel {
    V6(Box<MetalRetaimV6>),
    V7(Box<MetalRetaimV7>),
    V9(Box<MetalRetaimV9>),
}

impl MetalModel {
    fn metadata(&self) -> &CheckpointMetadata {
        match self {
            Self::V6(m) => m.metadata(),
            Self::V7(m) => m.metadata(),
            Self::V9(m) => m.metadata(),
        }
    }

    fn device_name(&self) -> String {
        match self {
            Self::V6(m) => m.device_name(),
            Self::V7(m) => m.device_name(),
            Self::V9(m) => m.device_name(),
        }
    }

    fn forward_search(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        match self {
            Self::V6(m) => m.forward_search(actor_obs, token_ids, char_equip_ids, action_mask, bsz),
            Self::V7(m) => m.forward_search(actor_obs, token_ids, char_equip_ids, action_mask, bsz),
            Self::V9(m) => m.forward_search(
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                action_mask,
                bsz,
            ),
        }
    }

    fn forward_search_with_belief(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        match self {
            Self::V6(m) => {
                m.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask, bsz)
            }
            Self::V7(m) => {
                m.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask, bsz)
            }
            Self::V9(m) => m.forward_search_with_belief(
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                action_mask,
                bsz,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_search_with_oracle(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        critic_priv: &[f32],
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        match self {
            Self::V6(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
                bsz,
            ),
            Self::V7(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
                bsz,
            ),
            Self::V9(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                critic_priv,
                action_mask,
                bsz,
            ),
        }
    }
}

/// Zero-Burn native Apple Silicon Metal [`SearchEvaluator`] implementation ready for
/// SO-ISMCTS search, Arena, Eval, and live Bot/KOTH serving.
///
/// Automatically dispatches `RetaimNet` v6 (`ARCH_NAME`), v7 (`ARCH_V7_NAME`), and v9
/// (`ARCH_V9_NAME`) checkpoints via [`MetalBatchEvaluator::from_file`] / [`MetalBatchEvaluator::load`].
pub struct MetalBatchEvaluator {
    model: RefCell<MetalModel>,
    fast_leaf: Option<RefCell<MetalModel>>,
}

fn load_metal_model(path: impl AsRef<Path>) -> Result<MetalModel, MetalError> {
    let mapped = MappedCheckpoint::open(path)?;
    if mapped.metadata().is_v9() {
        Ok(MetalModel::V9(Box::new(MetalRetaimV9::from_mapped(
            &mapped,
        )?)))
    } else if mapped.metadata().is_v7() {
        Ok(MetalModel::V7(Box::new(MetalRetaimV7::from_mapped(
            &mapped,
        )?)))
    } else {
        Ok(MetalModel::V6(Box::new(MetalRetaimV6::from_mapped(
            &mapped,
        )?)))
    }
}

impl MetalBatchEvaluator {
    /// Load a PyTorch `.safetensors` `RetaimNet` v6, v7, or v9 checkpoint onto native Metal,
    /// auto-dispatching based on the validated `"arch"` metadata header.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, MetalError> {
        Self::from_file(path)
    }

    /// Inspect a `.safetensors` checkpoint's `"arch"` header and seamlessly wrap
    /// [`MetalRetaimV6`] (`v6`), [`MetalRetaimV7`] (`v7`), or [`MetalRetaimV9`] (`v9`).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, MetalError> {
        let model = load_metal_model(path)?;
        Ok(Self {
            model: RefCell::new(model),
            fast_leaf: None,
        })
    }

    /// Attach a distilled `FastLeaf` checkpoint on native Metal for `d >= 2` leaf routing.
    /// Fails closed before GPU allocation if `arch`, `dims`, `vocab_hash`, or schema hashes differ.
    pub fn with_fast_leaf_file(mut self, path: impl AsRef<Path>) -> Result<Self, MetalError> {
        let mapped = MappedCheckpoint::open(path)?;
        self.metadata()
            .assert_fast_leaf_compatible(mapped.metadata())
            .map_err(MetalError::MetadataValidation)?;
        let fl = if mapped.metadata().is_v9() {
            MetalModel::V9(Box::new(MetalRetaimV9::from_mapped(&mapped)?))
        } else if mapped.metadata().is_v7() {
            MetalModel::V7(Box::new(MetalRetaimV7::from_mapped(&mapped)?))
        } else {
            MetalModel::V6(Box::new(MetalRetaimV6::from_mapped(&mapped)?))
        };
        self.fast_leaf = Some(RefCell::new(fl));
        Ok(self)
    }

    pub fn from_model(model: MetalRetaimV6) -> Self {
        Self {
            model: RefCell::new(MetalModel::V6(Box::new(model))),
            fast_leaf: None,
        }
    }

    pub fn from_model_v7(model: MetalRetaimV7) -> Self {
        Self {
            model: RefCell::new(MetalModel::V7(Box::new(model))),
            fast_leaf: None,
        }
    }

    pub fn from_model_v9(model: MetalRetaimV9) -> Self {
        Self {
            model: RefCell::new(MetalModel::V9(Box::new(model))),
            fast_leaf: None,
        }
    }

    pub fn metadata(&self) -> CheckpointMetadata {
        self.model.borrow().metadata().clone()
    }

    pub fn device_name(&self) -> String {
        self.model.borrow().device_name()
    }

    pub fn forward_search_with_belief_batch(
        &self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.model.borrow_mut().forward_search_with_belief(
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            action_mask,
            bsz,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_search_with_oracle_batch(
        &self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        critic_priv: &[f32],
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.model.borrow_mut().forward_search_with_oracle(
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            critic_priv,
            action_mask,
            bsz,
        )
    }
}

impl SearchEvaluator for MetalBatchEvaluator {
    #[inline]
    fn schema_version(&self) -> u32 {
        self.metadata().schema_version()
    }

    /// Native Metal shaders compile once at startup and run any `B = 1..=64` with zero padding waste.
    #[inline]
    fn uses_gpu_buckets(&self) -> bool {
        false
    }

    /// Keep large GPU wave batching (`max_reps = 2/4/8` + cold-tree-safe refill) without padding.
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
        let res = self
            .model
            .borrow_mut()
            .forward_search_with_belief(obs, tok, eq, my_deck, mask, 1)
            .unwrap_or_else(|e| panic!("MetalBatchEvaluator::eval_root_with_belief failed: {e}"));
        let mut out = Vec::with_capacity(ROOT_BELIEF_STRIDE);
        out.extend_from_slice(&res.log_probs);
        out.push(res.p_win[0]);
        let bel = res.belief.as_deref().unwrap_or(&[]);
        // Keep ROOT_BELIEF_STRIDE=187 (`[0..32]` dice/summary + `[32..64]` in_hand buckets),
        // intentionally dropping v10's trailing `in_pile` slice `[64..96]`.
        let keep = bel.len().min(PRIVILEGED_DIM);
        out.extend_from_slice(&bel[..keep]);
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
        if bsz == 0 {
            return Vec::new();
        }
        let res = self
            .model
            .borrow_mut()
            .forward_search(obs, tok, eq, my_deck, mask, bsz)
            .unwrap_or_else(|e| panic!("MetalBatchEvaluator::eval_leaves failed: {e}"));
        let mut out = Vec::with_capacity(bsz * LEAVES_STRIDE);
        for i in 0..bsz {
            out.extend_from_slice(
                &res.log_probs[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE],
            );
            out.push(res.p_win[i]);
        }
        out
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
        let res = self
            .model
            .borrow_mut()
            .forward_search_with_oracle(obs, tok, eq, my_deck, priv_v, mask, bsz)
            .unwrap_or_else(|e| panic!("MetalBatchEvaluator::eval_leaves_with_oracle failed: {e}"));
        let owin = res.oracle_win.as_deref().unwrap_or(&[]);
        let mut out = Vec::with_capacity(bsz * LEAVES_ORACLE_STRIDE);
        for i in 0..bsz {
            out.extend_from_slice(
                &res.log_probs[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE],
            );
            out.push(res.p_win[i]);
            out.push(owin[i]);
        }
        out
    }

    #[inline]
    fn has_fast_leaf(&self) -> bool {
        self.fast_leaf.is_some()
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
        if bsz == 0 {
            return Vec::new();
        }
        let Some(ref fl) = self.fast_leaf else {
            return self.eval_leaves_deck(obs, tok, eq, my_deck, mask, bsz);
        };
        let res = fl
            .borrow_mut()
            .forward_search(obs, tok, eq, my_deck, mask, bsz)
            .unwrap_or_else(|e| panic!("MetalBatchEvaluator::eval_fast_leaves failed: {e}"));
        let mut out = Vec::with_capacity(bsz * LEAVES_STRIDE);
        for i in 0..bsz {
            out.extend_from_slice(
                &res.log_probs[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE],
            );
            out.push(res.p_win[i]);
        }
        out
    }
}
