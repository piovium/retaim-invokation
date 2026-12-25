// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// End-to-end native Apple Silicon Metal forward pass for locked `RetaimNet-v7`
// (`v7.0-sheaf-evoformer-hypernet-adt`, `RetaimNetV7Config.v7_locked()`):
//   - Stack A1 (`GTS-Sheaf-Bus`): `SheafEquipRestriction` + fused MMA `BusIncidencePass`
//   - Stack A2 (`R0-HyperNet`): 2-layer Matchup Compiler (`d_m=192, h=4, L=2`) injecting
//     `z_char -> core[0..6]` and `z_matchup -> REGISTER_TOK_IDX (31)` ONLY, with `[u16; 6]`
//     matchup caching (`0.00 ms` per homogeneous MCTS leaf batch!) + seamless heterogeneous batches
//   - Stack A5 (`ADT`): 4-mode stateless FFN modulation `m_l = 1.0 + 0.5 * tanh(q_t @ W_mod_l)`
//   - Standard `Alt-A1-Fixed + Qwen Gate` trunk reusing `sdpa_qknorm_f16_mma` untouched.
//
// Executes an entire batch (`B = 1..=64`) inside a SINGLE `MTLCommandBuffer` using a
// persistent bump-allocated Unified Memory `SharedArena`.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use half::f16;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS, DENSE_VOCAB_SIZE,
    GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, STATIC_SEM_DIM, VOCAB_SIZE,
    build_dense_to_vocab_lut, build_static_sem_table,
};
use retaim_core::v2::gts_bus::{GTS_BUS_DIM, build_gts_bus_tables};

use crate::engine::{
    ARENA_ALIGN_BYTES, BatchTiming, BufferView, GemmConfig, MetalEngine, Pointer5BankConfig,
    RmsNormConfig, SdpaConfig, SdpaMaskMode, SharedBuffer,
};
use crate::error::MetalError;
use crate::model_v6::{
    CHAR_EQUIP_IN_DIM, CrossAttnWeights, EMB_DIM, FfnWeights, ForwardMode, HEAD_META_DIM,
    HybridBlockWeights, MAX_METAL_BATCH, MY_HANDS_LEN, MetalForwardResult, OracleCriticWeights,
    PTR_CTX_LEN, PTR_DIM, REGISTER_TOK_IDX, ResReLuSqWeights, SelfAttnWeights, TOKEN_IN_DIM,
    TOKEN_IN_PADDED_DIM, TOTAL_CHARS_LEN, concat_buffers, layer_schedule, pad_f16_rows,
    take_tensor, take_tensor_any_rows,
};
use crate::weights::{
    CheckpointMetadata, MappedCheckpoint, MetalWeightStore, WeightDType, insert_r0_fifo_pinned,
};

const MAX_R0_CACHE_ENTRIES: usize = 256;

struct SheafEquipWeights {
    w_r_h: SharedBuffer, // [D, D]
    w_ev: SharedBuffer,  // [2*D, 96] = cat(w_r_e [D, 96], w_v [D, 96])
}

struct SheafBusWeights {
    d_bus: usize,
    bus_prod: SharedBuffer,   // [VOCAB_SIZE, 32]
    bus_cons: SharedBuffer,   // [VOCAB_SIZE, 32]
    bus_in_w: SharedBuffer,   // [d_bus, D]
    bus_out_w: SharedBuffer,  // [D, d_bus]
    bus_gate_w: SharedBuffer, // [32, D]
    bus_gate_b: SharedBuffer, // [32]
}

enum EquipFusionWeights {
    Sheaf {
        equip: SheafEquipWeights,
        bus: SheafBusWeights,
    },
    Flat {
        char_equip_fc_w: SharedBuffer,
    },
}

struct R0BlockWeights {
    qkv: SharedBuffer,
    self_gate: SharedBuffer,
    o_proj: SharedBuffer,
    ffn: FfnWeights,
}

struct R0HyperNetWeights {
    d_m: usize,
    n_heads: usize,
    id_sem_proj_w: SharedBuffer, // [d_m, 96] = hcat(id_proj [d_m, 32], sem_proj [d_m, 64])
    char_pos_emb_w: SharedBuffer, // [6, d_m]
    blocks: Vec<R0BlockWeights>,
    out_char_proj_w: SharedBuffer,    // [D, d_m]
    out_matchup_proj_w: SharedBuffer, // [D, 2 * d_m]
    out_matchup_proj_b: SharedBuffer, // [D]
}

struct AdtWeights {
    n_modes: usize,
    router_w: SharedBuffer,  // [M, D]
    router_b: SharedBuffer,  // [M]
    mod_all_w: SharedBuffer, // [L, D, M]
}

struct CachedR0Entry {
    z_char: SharedBuffer,    // [6, D] FP16
    z_matchup: SharedBuffer, // [D] FP16
}

struct V7Weights {
    vocab_size: usize,
    d_pwin: usize,
    // Static LUTs
    dense_to_vocab_cpu: Vec<i32>,
    dense_to_vocab: SharedBuffer,
    static_sem: SharedBuffer,
    // Input / Embedding
    id_emb_w: SharedBuffer,
    equip_slot_emb_w: SharedBuffer,
    equip_fusion: EquipFusionWeights,
    r0_hypernet: Option<R0HyperNetWeights>,
    adt: Option<AdtWeights>,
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

pub(crate) fn split_f16_cols(
    engine: &MetalEngine,
    src: &SharedBuffer,
    rows: usize,
    cols_left: usize,
    cols_right: usize,
) -> Result<(SharedBuffer, SharedBuffer), MetalError> {
    let total_cols = cols_left + cols_right;
    let src_bytes = src.as_bytes();
    let expected_bytes = rows * total_cols * 2;
    if src_bytes.len() != expected_bytes {
        return Err(MetalError::InvalidDimensions(format!(
            "split_f16_cols byte mismatch: got {}, expected {expected_bytes}",
            src_bytes.len()
        )));
    }
    let mut left = engine.alloc_shared(rows * cols_left * 2)?;
    let mut right = engine.alloc_shared(rows * cols_right * 2)?;
    let l_bytes = left.as_bytes_mut();
    let r_bytes = right.as_bytes_mut();
    let src_stride = total_cols * 2;
    let l_stride = cols_left * 2;
    let r_stride = cols_right * 2;
    for row in 0..rows {
        let s0 = row * src_stride;
        l_bytes[row * l_stride..(row + 1) * l_stride]
            .copy_from_slice(&src_bytes[s0..s0 + l_stride]);
        r_bytes[row * r_stride..(row + 1) * r_stride]
            .copy_from_slice(&src_bytes[s0 + l_stride..s0 + src_stride]);
    }
    Ok((left, right))
}

pub(crate) fn hcat_f16_cols(
    engine: &MetalEngine,
    left: &SharedBuffer,
    right: &SharedBuffer,
    rows: usize,
    cols_left: usize,
    cols_right: usize,
) -> Result<SharedBuffer, MetalError> {
    let l_bytes = left.as_bytes();
    let r_bytes = right.as_bytes();
    let l_stride = cols_left * 2;
    let r_stride = cols_right * 2;
    let dst_stride = l_stride + r_stride;
    if l_bytes.len() != rows * l_stride || r_bytes.len() != rows * r_stride {
        return Err(MetalError::InvalidDimensions(format!(
            "hcat_f16_cols byte mismatch: left={}, right={}, expected {} & {}",
            l_bytes.len(),
            r_bytes.len(),
            rows * l_stride,
            rows * r_stride
        )));
    }
    let mut dst = engine.alloc_shared(rows * dst_stride)?;
    let d_bytes = dst.as_bytes_mut();
    for row in 0..rows {
        let d0 = row * dst_stride;
        d_bytes[d0..d0 + l_stride].copy_from_slice(&l_bytes[row * l_stride..(row + 1) * l_stride]);
        d_bytes[d0 + l_stride..d0 + dst_stride]
            .copy_from_slice(&r_bytes[row * r_stride..(row + 1) * r_stride]);
    }
    Ok(dst)
}

fn required_arena_bytes_v7(meta: &CheckpointMetadata, max_batch: usize) -> usize {
    let b = max_batch.max(1);
    let d = meta.d_model;
    let h = meta.heads;
    let l = meta.layers;
    let d_ff = if meta.relu_sq {
        d * meta.ffn_mult
    } else {
        d * 2
    };
    let ff_inter = if meta.relu_sq { d_ff } else { d_ff * 2 };
    let v7 = meta.v7.as_ref();
    let d_bus = (d / 2).max(16);
    let r0_d = v7.map_or(192, |v| v.r0_d_model);
    let r0_h = v7.map_or(4, |v| v.r0_n_heads);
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

    let f16_base = align(b * GLOBAL_FEAT_DIM * 2)
        + align(b * NUM_ENTITY_TOKENS * TOKEN_IN_PADDED_DIM * 2)
        + align(b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM * 2)
        + align(b * REGISTER_TOK_IDX * 2)
        + align(b * CONTEXT_TOKENS * 2)
        + align(b * MY_HANDS_LEN * 5 * 2)
        + align(b * d * 2) * 2
        + align(b * NUM_ENTITY_TOKENS * d * 2) * 2
        + align(b * TOTAL_CHARS_LEN * d * 2)
        + align(b * CORE_TOKENS * d * 2) * 2
        + align(b * CONTEXT_TOKENS * d * 2) * 2
        + align(b * PTR_CTX_LEN * d * 2) * 2
        + align(b * CONTEXT_TOKENS * 2 * d * 2)
        + align(b * CORE_TOKENS * d * 2)
        + align(b * CORE_TOKENS * 3 * d * 2)
        + align(b * CORE_TOKENS * h * 2)
        + align(b * CORE_TOKENS * d * 2)
        + align(b * CORE_TOKENS * ff_inter * 2)
        + align(b * CORE_TOKENS * d_ff * 2)
        + align(b * 3 * d * 2)
        + align(b * d * 2) * 5
        + align(b * (d + PRIVILEGED_DIM) * 2)
        + align(b * 2 * d * 2)
        + align(b * MY_HANDS_LEN * PTR_DIM * 2)
        + align(b * 20 * PTR_DIM * 2)
        + align(b * PTR_DIM * 2)
        + align(b * 5 * PTR_DIM * 2)
        + align(b * MY_HANDS_LEN * 5 * 2);

    let f16_v7 = align(b * CHAR_EQUIP_SLOTS * CHAR_EQUIP_IN_DIM * 2) // eq_in
        + align(b * CHAR_EQUIP_SLOTS * 2) // eq_present
        + align(b * TOTAL_CHARS_LEN * d * 2) * 2 // h_chars, r_h
        + align(b * CHAR_EQUIP_SLOTS * 2 * d * 2) // ev
        + align(b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM * 2) // r0_in
        + align(b * TOTAL_CHARS_LEN * r0_d * 2) * 4 // r0_h_a, r0_h_b, r0_norm, r0_attn_out
        + align(b * TOTAL_CHARS_LEN * 3 * r0_d * 2) // r0_qkv
        + align(b * TOTAL_CHARS_LEN * r0_h * 2) // r0_gate
        + align(b * TOTAL_CHARS_LEN * 4 * r0_d * 2) // r0_ff1
        + align(b * TOTAL_CHARS_LEN * 2 * r0_d * 2) // r0_ff2
        + align(b * 2 * r0_d * 2) // r0_pooled
        + align(b * TOTAL_CHARS_LEN * d * 2) // r0_z_char
        + align(b * d * 2) // r0_z_matchup
        + align(b * CORE_TOKENS * d_bus * 2) * 2 // bus_v_prod, bus_read
        + align(b * CORE_TOKENS * GTS_BUS_DIM * 2) // bus_gate_logits
        + align(l * b * d * 2); // ffn_mods

    f32_bytes + f16_base + f16_v7 + 4 * 1024 * 1024
}

fn load_r0_weights(
    engine: &MetalEngine,
    store: &mut MetalWeightStore,
    d_out: usize,
    d_m: usize,
    n_heads: usize,
    n_layers: usize,
    relu_sq: bool,
) -> Result<R0HyperNetWeights, MetalError> {
    let id_proj = take_tensor(store, "r0_hypernet.id_proj.weight", &[d_m, EMB_DIM])?;
    let sem_proj = take_tensor(store, "r0_hypernet.sem_proj.weight", &[d_m, STATIC_SEM_DIM])?;
    let id_sem_proj_w = hcat_f16_cols(engine, &id_proj, &sem_proj, d_m, EMB_DIM, STATIC_SEM_DIM)?;
    let char_pos_emb_w = take_tensor(
        store,
        "r0_hypernet.char_pos_emb.weight",
        &[TOTAL_CHARS_LEN, d_m],
    )?;

    let d_ff = d_m * 2;
    let mut blocks = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let qkv = take_tensor(
            store,
            &format!("r0_hypernet.blocks.{i}.qkv.weight"),
            &[3 * d_m, d_m],
        )?;
        let self_gate = take_tensor(
            store,
            &format!("r0_hypernet.blocks.{i}.self_gate.weight"),
            &[n_heads, d_m],
        )?;
        let o_proj = take_tensor(
            store,
            &format!("r0_hypernet.blocks.{i}.o_proj.weight"),
            &[d_m, d_m],
        )?;
        let ffn = if relu_sq {
            FfnWeights::ReLuSq {
                fc1: take_tensor(
                    store,
                    &format!("r0_hypernet.blocks.{i}.relu_fc1.weight"),
                    &[d_ff, d_m],
                )?,
                fc2: take_tensor(
                    store,
                    &format!("r0_hypernet.blocks.{i}.relu_fc2.weight"),
                    &[d_m, d_ff],
                )?,
                d_ff,
            }
        } else {
            FfnWeights::SwiGlu {
                gate_up: take_tensor(
                    store,
                    &format!("r0_hypernet.blocks.{i}.gate_up.weight"),
                    &[2 * d_ff, d_m],
                )?,
                down: take_tensor(
                    store,
                    &format!("r0_hypernet.blocks.{i}.down.weight"),
                    &[d_m, d_ff],
                )?,
                d_ff,
            }
        };
        blocks.push(R0BlockWeights {
            qkv,
            self_gate,
            o_proj,
            ffn,
        });
    }

    let out_char_proj_w = take_tensor(store, "r0_hypernet.out_char_proj.weight", &[d_out, d_m])?;
    let out_matchup_proj_w = take_tensor(
        store,
        "r0_hypernet.out_matchup_proj.weight",
        &[d_out, 2 * d_m],
    )?;
    let out_matchup_proj_b = take_tensor(store, "r0_hypernet.out_matchup_proj.bias", &[d_out])?;

    Ok(R0HyperNetWeights {
        d_m,
        n_heads,
        id_sem_proj_w,
        char_pos_emb_w,
        blocks,
        out_char_proj_w,
        out_matchup_proj_w,
        out_matchup_proj_b,
    })
}

pub(crate) fn is_v7_metal_allowed_unused_key(key: &str, use_structured_heads: bool) -> bool {
    if key.starts_with("critic_") || key.starts_with("aux_") {
        return true;
    }
    use_structured_heads
        && matches!(
            key,
            "belief_static_fc1.weight"
                | "belief_static_fc1.bias"
                | "belief_static_fc2.weight"
                | "belief_static_fc2.bias"
                | "hji_cbf_head.weight"
                | "hji_cbf_head.bias"
                | "pmp_lambda_head.weight"
                | "pmp_lambda_head.bias"
                | "v_jump_head.weight"
                | "v_jump_head.bias"
        )
}

/// End-to-end native Apple Silicon Metal `RetaimNet-v7` (locked `v7.0`) inference model.
pub struct MetalRetaimV7 {
    engine: MetalEngine,
    metadata: CheckpointMetadata,
    weights: V7Weights,
    r0_cache_enabled: bool,
    r0_cache: HashMap<[u16; TOTAL_CHARS_LEN], CachedR0Entry>,
    r0_cache_order: VecDeque<[u16; TOTAL_CHARS_LEN]>,
}

impl MetalRetaimV7 {
    /// Load any fail-closed validated PyTorch `.safetensors` `RetaimNet-v7` checkpoint directly
    /// onto Apple Silicon Metal Unified Memory (`FP16` weights + `FP32` output heads).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, MetalError> {
        let mapped = MappedCheckpoint::open(path)?;
        Self::from_mapped(&mapped)
    }

    /// Construct a `MetalRetaimV7` directly from an already-opened [`MappedCheckpoint`].
    pub(crate) fn from_mapped(mapped: &MappedCheckpoint) -> Result<Self, MetalError> {
        let meta = mapped.metadata().clone();
        let v7 = meta.v7.as_ref().ok_or_else(|| {
            MetalError::MetadataValidation(format!(
                "MetalRetaimV7 requires a v7 checkpoint, got `arch={}`",
                meta.arch
            ))
        })?;

        if v7.use_sheaf_sdpa || v7.use_mini_evoformer {
            return Err(MetalError::MetadataValidation(format!(
                "MetalRetaimV7 supports locked v7.0 (use_sheaf_sdpa=false, use_mini_evoformer=false), got use_sheaf_sdpa={}, use_mini_evoformer={}",
                v7.use_sheaf_sdpa, v7.use_mini_evoformer
            )));
        }

        let d = meta.d_model;
        let h = meta.heads;
        let d_head = d / h;
        if !d.is_multiple_of(4) || d > 1024 || d_head == 0 || d_head > 64 {
            return Err(MetalError::InvalidDimensions(format!(
                "MetalRetaimV7 requires d_model % 4 == 0, d_model <= 1024, and 1 <= d_head <= 64 (got d={d}, h={h}, d_head={d_head})"
            )));
        }
        if v7.use_sheaf_bus && v7.bus_channels != GTS_BUS_DIM {
            return Err(MetalError::InvalidDimensions(format!(
                "MetalRetaimV7 requires bus_channels={GTS_BUS_DIM}, got {}",
                v7.bus_channels
            )));
        }
        if v7.use_r0_hypernet {
            let r0_dh = v7.r0_d_model / v7.r0_n_heads;
            if !v7.r0_d_model.is_multiple_of(4) || r0_dh == 0 || r0_dh > 64 {
                return Err(MetalError::InvalidDimensions(format!(
                    "MetalRetaimV7 R0-HyperNet requires r0_d_model % 4 == 0 and 1 <= r0_d_head <= 64 (got d_m={}, h={}, dh={r0_dh})",
                    v7.r0_d_model, v7.r0_n_heads
                )));
            }
        }
        if v7.use_adt_modes && v7.adt_num_modes > 32 {
            return Err(MetalError::InvalidDimensions(format!(
                "MetalRetaimV7 ADT requires adt_num_modes <= 32, got {}",
                v7.adt_num_modes
            )));
        }

        let arena_bytes = required_arena_bytes_v7(&meta, MAX_METAL_BATCH);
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

        // Stack A1: GTS-Sheaf-Bus vs flat v6 char_equip_fc
        let equip_fusion = if v7.use_sheaf_bus {
            let (prod_f32, cons_f32) = build_gts_bus_tables();
            let prod_f16: Vec<f16> = prod_f32.into_iter().map(f16::from_f32).collect();
            let cons_f16: Vec<f16> = cons_f32.into_iter().map(f16::from_f32).collect();
            let bus_prod = engine.upload_f16(&prod_f16)?;
            let bus_cons = engine.upload_f16(&cons_f16)?;

            let w_r_raw = take_tensor(
                &mut store,
                "sheaf_equip.w_r.weight",
                &[d, d + CHAR_EQUIP_IN_DIM],
            )?;
            let (w_r_h, w_r_e) = split_f16_cols(&engine, &w_r_raw, d, d, CHAR_EQUIP_IN_DIM)?;
            let w_v = take_tensor(
                &mut store,
                "sheaf_equip.w_v.weight",
                &[d, CHAR_EQUIP_IN_DIM],
            )?;
            let w_ev = concat_buffers(&engine, &[&w_r_e, &w_v])?;

            let d_bus = (d / 2).max(16);
            let bus_in_w = take_tensor(&mut store, "sheaf_bus.bus_in.weight", &[d_bus, d])?;
            let bus_out_w = take_tensor(&mut store, "sheaf_bus.bus_out.weight", &[d, d_bus])?;
            let bus_gate_w =
                take_tensor(&mut store, "sheaf_bus.bus_gate.weight", &[GTS_BUS_DIM, d])?;
            let bus_gate_b = take_tensor(&mut store, "sheaf_bus.bus_gate.bias", &[GTS_BUS_DIM])?;

            EquipFusionWeights::Sheaf {
                equip: SheafEquipWeights { w_r_h, w_ev },
                bus: SheafBusWeights {
                    d_bus,
                    bus_prod,
                    bus_cons,
                    bus_in_w,
                    bus_out_w,
                    bus_gate_w,
                    bus_gate_b,
                },
            }
        } else {
            let char_equip_fc_w =
                take_tensor(&mut store, "char_equip_fc.weight", &[d, CHAR_EQUIP_IN_DIM])?;
            EquipFusionWeights::Flat { char_equip_fc_w }
        };

        // Stack A2: R0-HyperNet
        let r0_hypernet = if v7.use_r0_hypernet {
            Some(load_r0_weights(
                &engine,
                &mut store,
                d,
                v7.r0_d_model,
                v7.r0_n_heads,
                v7.r0_n_layers,
                meta.relu_sq,
            )?)
        } else {
            None
        };

        // Stack A5: ADT 4-mode FFN modulation
        let adt = if v7.use_adt_modes {
            let n_modes = v7.adt_num_modes;
            let router_w = take_tensor(&mut store, "adt_mode_router.weight", &[n_modes, d])?;
            let router_b = take_tensor(&mut store, "adt_mode_router.bias", &[n_modes])?;
            let mut layer_mods = Vec::with_capacity(meta.layers);
            for i in 0..meta.layers {
                layer_mods.push(take_tensor(
                    &mut store,
                    &format!("adt_mod.{i}.weight"),
                    &[d, n_modes],
                )?);
            }
            let refs: Vec<&SharedBuffer> = layer_mods.iter().collect();
            let mod_all_w = concat_buffers(&engine, &refs)?;
            Some(AdtWeights {
                n_modes,
                router_w,
                router_b,
                mod_all_w,
            })
        } else {
            None
        };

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
            .filter(|k| !is_v7_metal_allowed_unused_key(k, v7.use_structured_heads))
            .cloned()
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            return Err(MetalError::InvalidDimensions(format!(
                "safetensors v7 unexpected unused tensors: {unexpected:?}"
            )));
        }

        Ok(Self {
            engine,
            metadata: meta,
            weights: V7Weights {
                vocab_size,
                d_pwin,
                dense_to_vocab_cpu: dense_lut_i32,
                dense_to_vocab,
                static_sem,
                id_emb_w,
                equip_slot_emb_w,
                equip_fusion,
                r0_hypernet,
                adt,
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
            r0_cache_enabled: true,
            r0_cache: HashMap::new(),
            r0_cache_order: VecDeque::new(),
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

    /// Enable or disable `[u16; 6]` R0-HyperNet matchup caching (enabled by default).
    #[inline]
    pub fn set_r0_cache_enabled(&mut self, enabled: bool) {
        self.r0_cache_enabled = enabled;
    }

    /// Clear all cached R0-HyperNet matchup representations.
    #[inline]
    pub fn clear_r0_cache(&mut self) {
        self.r0_cache.clear();
        self.r0_cache_order.clear();
    }

    /// Number of currently cached R0-HyperNet 6-character matchups.
    #[inline]
    pub fn r0_cache_len(&self) -> usize {
        self.r0_cache.len()
    }

    #[inline]
    fn matchup_key_for_row(&self, token_ids: &[i32], row: usize) -> [u16; TOTAL_CHARS_LEN] {
        let base = row * NUM_ENTITY_TOKENS;
        let max_dense = (DENSE_VOCAB_SIZE - 1) as i32;
        let max_vocab = (self.weights.vocab_size.min(VOCAB_SIZE) - 1) as i32;
        let mut key = [0u16; TOTAL_CHARS_LEN];
        for (c, slot) in key.iter_mut().enumerate() {
            let raw = token_ids[base + c].clamp(0, max_dense) as usize;
            let mapped = self.weights.dense_to_vocab_cpu[raw].clamp(0, max_vocab);
            *slot = mapped as u16;
        }
        key
    }

    #[inline]
    fn extract_homogeneous_matchup_key(
        &self,
        token_ids: &[i32],
        bsz: usize,
    ) -> Option<[u16; TOTAL_CHARS_LEN]> {
        if bsz == 0 {
            return None;
        }
        let key0 = self.matchup_key_for_row(token_ids, 0);
        for b in 1..bsz {
            if self.matchup_key_for_row(token_ids, b) != key0 {
                return None;
            }
        }
        Some(key0)
    }

    fn insert_r0_cache_pinned(
        &mut self,
        key: [u16; TOTAL_CHARS_LEN],
        entry: CachedR0Entry,
        pinned: Option<&std::collections::HashSet<[u16; TOTAL_CHARS_LEN]>>,
    ) {
        insert_r0_fifo_pinned(
            &mut self.r0_cache,
            &mut self.r0_cache_order,
            MAX_R0_CACHE_ENTRIES,
            key,
            entry,
            pinned,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_r0_hypernet(
        batch: &mut crate::engine::ComputeBatch<'_>,
        arena: &crate::engine::SharedArena,
        w: &V7Weights,
        r0_w: &R0HyperNetWeights,
        in_tok: crate::engine::ArenaSlice,
        tok_row_stride: u32,
        r0_b: u32,
        d_u32: u32,
        vocab_clamped: u32,
        r0_in: crate::engine::ArenaSlice,
        r0_h_a: crate::engine::ArenaSlice,
        r0_h_b: crate::engine::ArenaSlice,
        r0_norm: crate::engine::ArenaSlice,
        r0_qkv: crate::engine::ArenaSlice,
        r0_gate: crate::engine::ArenaSlice,
        r0_attn: crate::engine::ArenaSlice,
        r0_ff1: crate::engine::ArenaSlice,
        r0_ff2: crate::engine::ArenaSlice,
        r0_pooled: crate::engine::ArenaSlice,
        zc_out_view: BufferView<'_>,
        zm_out_view: BufferView<'_>,
    ) -> Result<(), MetalError> {
        let r0_d = r0_w.d_m;
        let r0_d_u32 = r0_d as u32;
        let r0_h_u32 = r0_w.n_heads as u32;
        let r0_dh = (r0_d / r0_w.n_heads) as u32;
        let r0_d_bytes = r0_d * 2;
        let r0_rows = r0_b * TOTAL_CHARS_LEN as u32;

        batch.pack_r0_chars_f16(
            arena.view(in_tok),
            w.dense_to_vocab.view(),
            w.id_emb_w.view(),
            w.static_sem.view(),
            arena.view(r0_in),
            r0_b,
            DENSE_VOCAB_SIZE as u32,
            vocab_clamped,
            tok_row_stride,
        )?;
        batch.gemm_f16(
            arena.view(r0_in),
            r0_w.id_sem_proj_w.view(),
            None,
            None,
            arena.view(r0_h_b),
            GemmConfig::new(r0_rows, r0_d_u32, CHAR_EQUIP_IN_DIM as u32),
        )?;
        batch.rmsnorm_f16(
            arena.view(r0_h_b),
            None,
            None,
            arena.view(r0_norm),
            None,
            RmsNormConfig {
                apply_silu: true,
                ..RmsNormConfig::new(r0_rows, r0_d_u32)
            },
        )?;
        batch.add_pos_emb_f16(
            arena.view(r0_norm),
            r0_w.char_pos_emb_w.view(),
            arena.view(r0_h_a),
            r0_b,
            TOTAL_CHARS_LEN as u32,
            r0_d_u32,
        )?;

        let mut cur_r0 = r0_h_a;
        let mut nxt_r0 = r0_h_b;
        for r0_blk in &r0_w.blocks {
            batch.rmsnorm_f16(
                arena.view(cur_r0),
                None,
                None,
                arena.view(r0_norm),
                None,
                RmsNormConfig::new(r0_rows, r0_d_u32),
            )?;
            batch.gemm_f16(
                arena.view(r0_norm),
                r0_blk.qkv.view(),
                None,
                None,
                arena.view(r0_qkv),
                GemmConfig::new(r0_rows, 3 * r0_d_u32, r0_d_u32),
            )?;
            batch.gemm_f16(
                arena.view(r0_norm),
                r0_blk.self_gate.view(),
                None,
                None,
                arena.view(r0_gate),
                GemmConfig::new(r0_rows, r0_h_u32, r0_d_u32),
            )?;
            batch.sdpa_qknorm_f16(
                arena.subview(r0_qkv, 0),
                arena.subview(r0_qkv, r0_d_bytes),
                arena.subview(r0_qkv, 2 * r0_d_bytes),
                None,
                Some(arena.view(r0_gate)),
                arena.view(r0_attn),
                SdpaConfig {
                    batch: r0_b,
                    seq_q: TOTAL_CHARS_LEN as u32,
                    seq_k: TOTAL_CHARS_LEN as u32,
                    n_heads: r0_h_u32,
                    d_head: r0_dh,
                    q_row_stride: 3 * r0_d_u32,
                    k_row_stride: 3 * r0_d_u32,
                    v_row_stride: 3 * r0_d_u32,
                    o_row_stride: r0_d_u32,
                    scale: (r0_dh as f32).sqrt().recip(),
                    eps: 1e-5,
                    apply_qk_norm: true,
                    mask_mode: SdpaMaskMode::None,
                    apply_qwen_gate: true,
                },
            )?;
            batch.gemm_f16(
                arena.view(r0_attn),
                r0_blk.o_proj.view(),
                None,
                Some(arena.view(cur_r0)),
                arena.view(nxt_r0),
                GemmConfig {
                    m: r0_rows,
                    n: r0_d_u32,
                    k: r0_d_u32,
                    has_bias: false,
                    has_residual: true,
                    apply_relu_sq: false,
                },
            )?;
            std::mem::swap(&mut cur_r0, &mut nxt_r0);

            batch.rmsnorm_f16(
                arena.view(cur_r0),
                None,
                None,
                arena.view(r0_norm),
                None,
                RmsNormConfig::new(r0_rows, r0_d_u32),
            )?;
            match &r0_blk.ffn {
                FfnWeights::ReLuSq { fc1, fc2, d_ff } => {
                    batch.gemm_f16(
                        arena.view(r0_norm),
                        fc1.view(),
                        None,
                        None,
                        arena.view(r0_ff1),
                        GemmConfig {
                            m: r0_rows,
                            n: *d_ff as u32,
                            k: r0_d_u32,
                            has_bias: false,
                            has_residual: false,
                            apply_relu_sq: true,
                        },
                    )?;
                    batch.gemm_f16(
                        arena.view(r0_ff1),
                        fc2.view(),
                        None,
                        Some(arena.view(cur_r0)),
                        arena.view(nxt_r0),
                        GemmConfig {
                            m: r0_rows,
                            n: r0_d_u32,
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
                        arena.view(r0_norm),
                        gate_up.view(),
                        None,
                        None,
                        arena.view(r0_ff1),
                        GemmConfig::new(r0_rows, (*d_ff * 2) as u32, r0_d_u32),
                    )?;
                    batch.swiglu_f16(
                        arena.view(r0_ff1),
                        arena.view(r0_ff2),
                        r0_rows,
                        *d_ff as u32,
                    )?;
                    batch.gemm_f16(
                        arena.view(r0_ff2),
                        down.view(),
                        None,
                        Some(arena.view(cur_r0)),
                        arena.view(nxt_r0),
                        GemmConfig {
                            m: r0_rows,
                            n: r0_d_u32,
                            k: *d_ff as u32,
                            has_bias: false,
                            has_residual: true,
                            apply_relu_sq: false,
                        },
                    )?;
                }
            }
            std::mem::swap(&mut cur_r0, &mut nxt_r0);
        }

        batch.rmsnorm_f16(
            arena.view(cur_r0),
            None,
            None,
            arena.view(r0_norm),
            None,
            RmsNormConfig::new(r0_rows, r0_d_u32),
        )?;
        batch.gemm_f16(
            arena.view(r0_norm),
            r0_w.out_char_proj_w.view(),
            None,
            None,
            zc_out_view,
            GemmConfig::new(r0_rows, d_u32, r0_d_u32),
        )?;
        batch.r0_pool_mean_f16(arena.view(r0_norm), arena.view(r0_pooled), r0_b, r0_d_u32)?;
        batch.gemm_f16(
            arena.view(r0_pooled),
            r0_w.out_matchup_proj_w.view(),
            Some(r0_w.out_matchup_proj_b.view()),
            None,
            zm_out_view,
            GemmConfig {
                m: r0_b,
                n: d_u32,
                k: 2 * r0_d_u32,
                has_bias: true,
                has_residual: false,
                apply_relu_sq: false,
            },
        )?;
        Ok(())
    }

    fn populate_r0_cache_for_keys(
        &mut self,
        missing: &[([u16; TOTAL_CHARS_LEN], [i32; TOTAL_CHARS_LEN])],
        pinned: &std::collections::HashSet<[u16; TOTAL_CHARS_LEN]>,
    ) -> Result<(), MetalError> {
        if missing.is_empty() || self.weights.r0_hypernet.is_none() {
            return Ok(());
        }
        let d = self.metadata.d_model;
        let d_u32 = d as u32;
        let vocab_clamped = self.weights.vocab_size.min(VOCAB_SIZE) as u32;
        let (r0_d, r0_h) = {
            let r0_w = self.weights.r0_hypernet.as_ref().expect("checked");
            (r0_w.d_m, r0_w.n_heads)
        };
        let zc_row_bytes = TOTAL_CHARS_LEN * d * 2;
        let zm_row_bytes = d * 2;

        for chunk in missing.chunks(MAX_METAL_BATCH) {
            let r0_b = chunk.len();
            let mut packed_tok = Vec::with_capacity(r0_b * TOTAL_CHARS_LEN);
            for (_, raw_key) in chunk {
                packed_tok.extend_from_slice(raw_key);
            }
            let (
                in_tok,
                r0_in,
                r0_h_a,
                r0_h_b,
                r0_norm,
                r0_qkv,
                r0_gate,
                r0_attn,
                r0_ff1,
                r0_ff2,
                r0_pooled,
                r0_zc_arena,
                r0_zm_arena,
            ) = {
                let arena = self.engine.arena_mut();
                arena.reset();
                let in_tok = arena.alloc_i32(r0_b * TOTAL_CHARS_LEN)?;
                arena.write_i32(in_tok, &packed_tok)?;
                let r0_in = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM)?;
                let r0_h_a = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                let r0_h_b = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                let r0_norm = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                let r0_qkv = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 3 * r0_d)?;
                let r0_gate = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_h)?;
                let r0_attn = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                let r0_ff1 = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 4 * r0_d)?;
                let r0_ff2 = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 2 * r0_d)?;
                let r0_pooled = arena.alloc_f16(r0_b * 2 * r0_d)?;
                let r0_zc_arena = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * d)?;
                let r0_zm_arena = arena.alloc_f16(r0_b * d)?;
                (
                    in_tok,
                    r0_in,
                    r0_h_a,
                    r0_h_b,
                    r0_norm,
                    r0_qkv,
                    r0_gate,
                    r0_attn,
                    r0_ff1,
                    r0_ff2,
                    r0_pooled,
                    r0_zc_arena,
                    r0_zm_arena,
                )
            };

            let w = &self.weights;
            let r0_w = w.r0_hypernet.as_ref().expect("checked");
            self.engine.encode_batch(|batch| {
                let arena = self.engine.arena();
                Self::encode_r0_hypernet(
                    batch,
                    arena,
                    w,
                    r0_w,
                    in_tok,
                    TOTAL_CHARS_LEN as u32,
                    r0_b as u32,
                    d_u32,
                    vocab_clamped,
                    r0_in,
                    r0_h_a,
                    r0_h_b,
                    r0_norm,
                    r0_qkv,
                    r0_gate,
                    r0_attn,
                    r0_ff1,
                    r0_ff2,
                    r0_pooled,
                    arena.view(r0_zc_arena),
                    arena.view(r0_zm_arena),
                )
            })?;

            let mut entries = Vec::with_capacity(r0_b);
            {
                let abytes = self.engine.arena().buffer().as_bytes();
                for (i, &(key, _)) in chunk.iter().enumerate() {
                    let mut z_char = self.engine.alloc_shared(zc_row_bytes)?;
                    let zc_off = r0_zc_arena.offset_bytes + i * zc_row_bytes;
                    z_char
                        .as_bytes_mut()
                        .copy_from_slice(&abytes[zc_off..zc_off + zc_row_bytes]);
                    let mut z_matchup = self.engine.alloc_shared(zm_row_bytes)?;
                    let zm_off = r0_zm_arena.offset_bytes + i * zm_row_bytes;
                    z_matchup
                        .as_bytes_mut()
                        .copy_from_slice(&abytes[zm_off..zm_off + zm_row_bytes]);
                    entries.push((key, CachedR0Entry { z_char, z_matchup }));
                }
            }
            for (key, entry) in entries {
                self.insert_r0_cache_pinned(key, entry, Some(pinned));
            }
        }
        Ok(())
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
        let n_layers = self.metadata.layers;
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
        let vocab_clamped = self.weights.vocab_size.min(VOCAB_SIZE) as u32;

        // Decide R0-HyperNet execution plan (cache hit = 0 dispatches / 0.00 ms;
        // heterogeneous batch w/ cache enabled = compile only missing unique keys once, then
        // CPU-gather cached slices into arena with 0 R0 dispatches in main CB;
        // cache miss on homogeneous batch = B=1 compiled directly into new cached SharedBuffers;
        // cache disabled = full B compiled into arena).
        enum R0ExecPlan {
            Disabled,
            CacheHit([u16; TOTAL_CHARS_LEN]),
            GatheredCache(Vec<[u16; TOTAL_CHARS_LEN]>),
            CacheMiss {
                key: [u16; TOTAL_CHARS_LEN],
                entry: CachedR0Entry,
            },
            BatchArena,
        }

        let r0_plan = if self.weights.r0_hypernet.is_some() {
            if self.r0_cache_enabled {
                if let Some(key) = self.extract_homogeneous_matchup_key(token_ids, bsz) {
                    if self.r0_cache.contains_key(&key) {
                        R0ExecPlan::CacheHit(key)
                    } else {
                        let z_char = self.engine.alloc_shared(TOTAL_CHARS_LEN * d * 2)?;
                        let z_matchup = self.engine.alloc_shared(d * 2)?;
                        R0ExecPlan::CacheMiss {
                            key,
                            entry: CachedR0Entry { z_char, z_matchup },
                        }
                    }
                } else {
                    let mut row_keys = Vec::with_capacity(bsz);
                    let mut missing: Vec<([u16; TOTAL_CHARS_LEN], [i32; TOTAL_CHARS_LEN])> =
                        Vec::new();
                    let mut seen_missing: std::collections::HashSet<[u16; TOTAL_CHARS_LEN]> =
                        std::collections::HashSet::new();
                    for row in 0..bsz {
                        let key = self.matchup_key_for_row(token_ids, row);
                        if !self.r0_cache.contains_key(&key) && seen_missing.insert(key) {
                            let base = row * NUM_ENTITY_TOKENS;
                            let mut raw_key = [0i32; TOTAL_CHARS_LEN];
                            raw_key.copy_from_slice(&token_ids[base..base + TOTAL_CHARS_LEN]);
                            missing.push((key, raw_key));
                        }
                        row_keys.push(key);
                    }
                    if !missing.is_empty() {
                        let pinned: std::collections::HashSet<[u16; TOTAL_CHARS_LEN]> =
                            row_keys.iter().copied().collect();
                        self.populate_r0_cache_for_keys(&missing, &pinned)?;
                    }
                    R0ExecPlan::GatheredCache(row_keys)
                }
            } else {
                R0ExecPlan::BatchArena
            }
        } else {
            R0ExecPlan::Disabled
        };

        let use_sheaf = matches!(self.weights.equip_fusion, EquipFusionWeights::Sheaf { .. });
        let d_bus = match &self.weights.equip_fusion {
            EquipFusionWeights::Sheaf { bus, .. } => bus.d_bus,
            EquipFusionWeights::Flat { .. } => 0,
        };
        let r0_dims = self
            .weights
            .r0_hypernet
            .as_ref()
            .map(|r| (r.d_m, r.n_heads));
        let has_adt = self.weights.adt.is_some();

        // 1. Reset bump arena & stage host inputs directly into Unified Memory (zero allocations).
        let (
            in_obs,
            in_tok,
            in_eq,
            in_mask,
            in_priv,
            g_feat,
            t_in,
            char_eq_in_flat,
            eq_in_v7,
            eq_present_v7,
            h_chars,
            sheaf_r_h,
            sheaf_ev,
            core_live,
            ctx_bias,
            hand_bank_oh,
            g_lin,
            g_proj,
            tok_lin,
            e_tok_raw,
            char_eq_proj,
            r0_gathered_slices,
            r0_scratch,
            bus_scratch,
            ffn_mods_slice,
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
            let char_eq_in_flat = if !use_sheaf {
                Some(arena.alloc_f16(bsz * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM)?)
            } else {
                None
            };
            let eq_in_v7 = if use_sheaf {
                Some(arena.alloc_f16(bsz * CHAR_EQUIP_SLOTS * CHAR_EQUIP_IN_DIM)?)
            } else {
                None
            };
            let eq_present_v7 = if use_sheaf {
                Some(arena.alloc_f16(bsz * CHAR_EQUIP_SLOTS)?)
            } else {
                None
            };
            let h_chars = if use_sheaf {
                Some(arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?)
            } else {
                None
            };
            let sheaf_r_h = if use_sheaf {
                Some(arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?)
            } else {
                None
            };
            let sheaf_ev = if use_sheaf {
                Some(arena.alloc_f16(bsz * CHAR_EQUIP_SLOTS * 2 * d)?)
            } else {
                None
            };

            let core_live = arena.alloc_f16(bsz * REGISTER_TOK_IDX)?;
            let ctx_bias = arena.alloc_f16(bsz * CONTEXT_TOKENS)?;
            let hand_bank_oh = arena.alloc_f16(bsz * MY_HANDS_LEN * 5)?;

            let g_lin = arena.alloc_f16(bsz * d)?;
            let g_proj = arena.alloc_f16(bsz * d)?;
            let tok_lin = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * d)?;
            let e_tok_raw = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * d)?;
            let char_eq_proj = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;

            let r0_gathered_slices = if let R0ExecPlan::GatheredCache(ref row_keys) = r0_plan {
                let zc_row_bytes = TOTAL_CHARS_LEN * d * 2;
                let zm_row_bytes = d * 2;
                let r0_zc = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;
                let r0_zm = arena.alloc_f16(bsz * d)?;
                let abytes = arena.buffer_mut().as_bytes_mut();
                for (row, key) in row_keys.iter().enumerate() {
                    let cached = self
                        .r0_cache
                        .get(key)
                        .expect("populate_r0_cache_for_keys ensured cache hit");
                    let zc_off = r0_zc.offset_bytes + row * zc_row_bytes;
                    abytes[zc_off..zc_off + zc_row_bytes].copy_from_slice(cached.z_char.as_bytes());
                    let zm_off = r0_zm.offset_bytes + row * zm_row_bytes;
                    abytes[zm_off..zm_off + zm_row_bytes]
                        .copy_from_slice(cached.z_matchup.as_bytes());
                }
                Some((r0_zc, r0_zm))
            } else {
                None
            };

            let r0_scratch = if let Some((r0_d, r0_h)) = r0_dims {
                let r0_b = match &r0_plan {
                    R0ExecPlan::CacheMiss { .. } => 1,
                    R0ExecPlan::BatchArena => bsz,
                    R0ExecPlan::Disabled
                    | R0ExecPlan::CacheHit(_)
                    | R0ExecPlan::GatheredCache(_) => 0,
                };
                if r0_b > 0 {
                    let r0_in = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM)?;
                    let r0_h_a = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                    let r0_h_b = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                    let r0_norm = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                    let r0_qkv = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 3 * r0_d)?;
                    let r0_gate = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_h)?;
                    let r0_attn = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?;
                    let r0_ff1 = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 4 * r0_d)?;
                    let r0_ff2 = arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 2 * r0_d)?;
                    let r0_pooled = arena.alloc_f16(r0_b * 2 * r0_d)?;
                    let r0_z_char = if matches!(r0_plan, R0ExecPlan::BatchArena) {
                        Some(arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * d)?)
                    } else {
                        None
                    };
                    let r0_z_matchup = if matches!(r0_plan, R0ExecPlan::BatchArena) {
                        Some(arena.alloc_f16(r0_b * d)?)
                    } else {
                        None
                    };
                    Some((
                        r0_b as u32,
                        r0_in,
                        r0_h_a,
                        r0_h_b,
                        r0_norm,
                        r0_qkv,
                        r0_gate,
                        r0_attn,
                        r0_ff1,
                        r0_ff2,
                        r0_pooled,
                        r0_z_char,
                        r0_z_matchup,
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            let bus_scratch = if use_sheaf {
                let bus_v_prod = arena.alloc_f16(bsz * CORE_TOKENS * d_bus)?;
                let bus_gate_logits = arena.alloc_f16(bsz * CORE_TOKENS * GTS_BUS_DIM)?;
                let bus_read = arena.alloc_f16(bsz * CORE_TOKENS * d_bus)?;
                Some((bus_v_prod, bus_gate_logits, bus_read))
            } else {
                None
            };

            let ffn_mods_slice = if has_adt {
                Some(arena.alloc_f16(n_layers * bsz * d)?)
            } else {
                None
            };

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
                char_eq_in_flat,
                eq_in_v7,
                eq_present_v7,
                h_chars,
                sheaf_r_h,
                sheaf_ev,
                core_live,
                ctx_bias,
                hand_bank_oh,
                g_lin,
                g_proj,
                tok_lin,
                e_tok_raw,
                char_eq_proj,
                r0_gathered_slices,
                r0_scratch,
                bus_scratch,
                ffn_mods_slice,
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

        // 2. Encode the ENTIRE v7 forward pass into ONE single Metal command buffer.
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
                vocab_clamped,
                TOKEN_IN_PADDED_DIM as u32,
            )?;

            match &w.equip_fusion {
                EquipFusionWeights::Sheaf { .. } => {
                    batch.pack_global_and_equip_v7_f16(
                        arena.view(in_obs),
                        arena.view(in_eq),
                        w.dense_to_vocab.view(),
                        w.id_emb_w.view(),
                        w.equip_slot_emb_w.view(),
                        w.static_sem.view(),
                        arena.view(g_feat),
                        arena.view(eq_in_v7.unwrap()),
                        arena.view(eq_present_v7.unwrap()),
                        b,
                        DENSE_VOCAB_SIZE as u32,
                        vocab_clamped,
                    )?;
                }
                EquipFusionWeights::Flat { .. } => {
                    batch.pack_global_and_equip_f16(
                        arena.view(in_obs),
                        arena.view(in_eq),
                        w.dense_to_vocab.view(),
                        w.id_emb_w.view(),
                        w.equip_slot_emb_w.view(),
                        w.static_sem.view(),
                        arena.view(g_feat),
                        arena.view(char_eq_in_flat.unwrap()),
                        b,
                        DENSE_VOCAB_SIZE as u32,
                        vocab_clamped,
                    )?;
                }
            }

            // --- Stage 2: Input projections + SiLU(RMSNorm) ---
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

            // --- Stage 2a (Stack A1 Part 1): SheafEquipRestriction vs flat char_equip_fc ---
            match &w.equip_fusion {
                EquipFusionWeights::Sheaf { equip, .. } => {
                    let hc = h_chars.unwrap();
                    let rh = sheaf_r_h.unwrap();
                    let ev = sheaf_ev.unwrap();
                    let eq_in = eq_in_v7.unwrap();
                    let eq_pres = eq_present_v7.unwrap();

                    batch.gather_chars_f16(arena.view(e_tok_raw), arena.view(hc), b, d_u32)?;
                    batch.gemm_f16(
                        arena.view(hc),
                        equip.w_r_h.view(),
                        None,
                        None,
                        arena.view(rh),
                        GemmConfig::new(b * TOTAL_CHARS_LEN as u32, d_u32, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(eq_in),
                        equip.w_ev.view(),
                        None,
                        None,
                        arena.view(ev),
                        GemmConfig::new(
                            b * CHAR_EQUIP_SLOTS as u32,
                            2 * d_u32,
                            CHAR_EQUIP_IN_DIM as u32,
                        ),
                    )?;
                    batch.sheaf_equip_reduce_f16(
                        arena.view(rh),
                        arena.view(ev),
                        arena.view(eq_pres),
                        arena.view(char_eq_proj),
                        b,
                        d_u32,
                    )?;
                }
                EquipFusionWeights::Flat { char_equip_fc_w } => {
                    batch.gemm_f16(
                        arena.view(char_eq_in_flat.unwrap()),
                        char_equip_fc_w.view(),
                        None,
                        None,
                        arena.view(char_eq_proj),
                        GemmConfig::new(
                            b * TOTAL_CHARS_LEN as u32,
                            d_u32,
                            CHAR_EQUIP_IN_DIM as u32,
                        ),
                    )?;
                }
            }

            // --- Stage 2b (Stack A2): R0-HyperNet (skipped completely on matchup cache hit / gathered cache!) ---
            let (r0_zc_view, r0_zm_view, r0_broadcast): (
                Option<BufferView<'_>>,
                Option<BufferView<'_>>,
                bool,
            ) = match (&w.r0_hypernet, &r0_plan) {
                (Some(_), R0ExecPlan::CacheHit(key)) => {
                    let cached = self.r0_cache.get(key).expect("verified cache hit");
                    (
                        Some(cached.z_char.view()),
                        Some(cached.z_matchup.view()),
                        true,
                    )
                }
                (Some(_), R0ExecPlan::GatheredCache(_)) => {
                    let (zc, zm) = r0_gathered_slices.expect("allocated gathered r0 slices");
                    (Some(arena.view(zc)), Some(arena.view(zm)), false)
                }
                (Some(r0_w), R0ExecPlan::CacheMiss { .. })
                | (Some(r0_w), R0ExecPlan::BatchArena) => {
                    let (
                        r0_b,
                        r0_in,
                        r0_h_a,
                        r0_h_b,
                        r0_norm,
                        r0_qkv,
                        r0_gate,
                        r0_attn,
                        r0_ff1,
                        r0_ff2,
                        r0_pooled,
                        r0_zc_arena,
                        r0_zm_arena,
                    ) = r0_scratch.expect("allocated r0 scratch");

                    let (zc_out_view, zm_out_view, is_bcast) = match &r0_plan {
                        R0ExecPlan::CacheMiss { entry, .. } => {
                            (entry.z_char.view(), entry.z_matchup.view(), true)
                        }
                        R0ExecPlan::BatchArena => (
                            arena.view(r0_zc_arena.unwrap()),
                            arena.view(r0_zm_arena.unwrap()),
                            false,
                        ),
                        _ => unreachable!(),
                    };

                    Self::encode_r0_hypernet(
                        batch,
                        arena,
                        w,
                        r0_w,
                        in_tok,
                        NUM_ENTITY_TOKENS as u32,
                        r0_b,
                        d_u32,
                        vocab_clamped,
                        r0_in,
                        r0_h_a,
                        r0_h_b,
                        r0_norm,
                        r0_qkv,
                        r0_gate,
                        r0_attn,
                        r0_ff1,
                        r0_ff2,
                        r0_pooled,
                        zc_out_view,
                        zm_out_view,
                    )?;
                    (Some(zc_out_view), Some(zm_out_view), is_bcast)
                }
                _ => (None, None, false),
            };

            // --- Stage 2c: Split & fuse Core 32 + Context 64 + R0 injection (chars 0..6 & reg 31 ONLY) ---
            batch.split_fuse_core_ctx_v7_f16(
                arena.view(e_tok_raw),
                arena.view(char_eq_proj),
                arena.view(g_proj),
                w.core_pos_emb_w.view(),
                w.ctx_pos_emb_w.view(),
                r0_zc_view,
                r0_zm_view,
                arena.view(core_a),
                arena.view(ctx_tok),
                arena.view(ptr_ctx_raw),
                b,
                d_u32,
                r0_broadcast,
            )?;

            let mut cur_core = core_a;
            let mut nxt_core = core_b;
            let core_rows = b * CORE_TOKENS as u32;

            // --- Stage 2d (Stack A1 Part 2): BusIncidencePass over Core 32 ---
            if let EquipFusionWeights::Sheaf { bus, .. } = &w.equip_fusion {
                let (bus_v_prod, bus_gate_logits, bus_read) =
                    bus_scratch.expect("allocated bus scratch");
                let d_bus_u32 = bus.d_bus as u32;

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
                    bus.bus_in_w.view(),
                    None,
                    None,
                    arena.view(bus_v_prod),
                    GemmConfig::new(core_rows, d_bus_u32, d_u32),
                )?;
                batch.gemm_f16(
                    arena.view(h_norm),
                    bus.bus_gate_w.view(),
                    Some(bus.bus_gate_b.view()),
                    None,
                    arena.view(bus_gate_logits),
                    GemmConfig {
                        m: core_rows,
                        n: GTS_BUS_DIM as u32,
                        k: d_u32,
                        has_bias: true,
                        has_residual: false,
                        apply_relu_sq: false,
                    },
                )?;
                batch.bus_incidence_pass_f16(
                    arena.view(in_obs),
                    arena.view(in_tok),
                    w.dense_to_vocab.view(),
                    bus.bus_prod.view(),
                    bus.bus_cons.view(),
                    arena.view(bus_v_prod),
                    arena.view(bus_gate_logits),
                    arena.view(bus_read),
                    b,
                    d_bus_u32,
                    DENSE_VOCAB_SIZE as u32,
                    vocab_clamped,
                )?;
                batch.gemm_f16(
                    arena.view(bus_read),
                    bus.bus_out_w.view(),
                    None,
                    Some(arena.view(cur_core)),
                    arena.view(nxt_core),
                    GemmConfig {
                        m: core_rows,
                        n: d_u32,
                        k: d_bus_u32,
                        has_bias: false,
                        has_residual: true,
                        apply_relu_sq: false,
                    },
                )?;
                std::mem::swap(&mut cur_core, &mut nxt_core);
            }

            // --- Stage 2e (Stack A5): ADT 4-mode router -> per-layer FFN modulations ---
            if let (Some(adt_w), Some(mods_sl)) = (&w.adt, ffn_mods_slice) {
                batch.adt_compute_mods_f16(
                    arena.view(cur_core),
                    adt_w.router_w.view(),
                    adt_w.router_b.view(),
                    adt_w.mod_all_w.view(),
                    arena.view(mods_sl),
                    b,
                    d_u32,
                    adt_w.n_modes as u32,
                    n_layers as u32,
                )?;
            }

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

            // --- Stage 4: L Alt-A1-Fixed HybridBlocks on Core 32 (untouched sdpa_qknorm_f16_mma!) ---
            for (layer_idx, blk) in w.blocks.iter().enumerate() {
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

                // 4c. Core FFN (ReLU² or SwiGLU) + optional ADT modulation
                batch.rmsnorm_f16(
                    arena.view(cur_core),
                    None,
                    None,
                    arena.view(h_norm),
                    None,
                    RmsNormConfig::new(core_rows, d_u32),
                )?;
                match (&blk.ffn, ffn_mods_slice) {
                    (FfnWeights::ReLuSq { fc1, fc2, d_ff }, Some(mods_sl)) => {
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
                            None,
                            arena.view(attn_out),
                            GemmConfig::new(core_rows, d_u32, *d_ff as u32),
                        )?;
                        batch.adt_mod_residual_f16(
                            arena.view(cur_core),
                            arena.view(attn_out),
                            arena.view(mods_sl),
                            arena.view(nxt_core),
                            b,
                            CORE_TOKENS as u32,
                            d_u32,
                            layer_idx as u32,
                        )?;
                    }
                    (FfnWeights::ReLuSq { fc1, fc2, d_ff }, None) => {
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
                    (
                        FfnWeights::SwiGlu {
                            gate_up,
                            down,
                            d_ff,
                        },
                        Some(mods_sl),
                    ) => {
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
                            None,
                            arena.view(attn_out),
                            GemmConfig::new(core_rows, d_u32, *d_ff as u32),
                        )?;
                        batch.adt_mod_residual_f16(
                            arena.view(cur_core),
                            arena.view(attn_out),
                            arena.view(mods_sl),
                            arena.view(nxt_core),
                            b,
                            CORE_TOKENS as u32,
                            d_u32,
                            layer_idx as u32,
                        )?;
                    }
                    (
                        FfnWeights::SwiGlu {
                            gate_up,
                            down,
                            d_ff,
                        },
                        None,
                    ) => {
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
                arena.view(ff_buf1),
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

            let ctx_raw_slice = ctx_a;
            let mut ctx_h3_slice = ctx_a;
            if !w.actor_h3.is_empty() {
                let mut cur_h = ctx_a;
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
                }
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
        let (log_probs, p_win, belief, oracle_win) = {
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
            (log_probs, p_win, belief, oracle_win)
        };

        // 4. Commit newly compiled matchup entry to R0 cache after GPU completion.
        if let R0ExecPlan::CacheMiss { key, entry } = r0_plan {
            self.insert_r0_cache_pinned(key, entry, None);
        }

        Ok(MetalForwardResult {
            log_probs,
            p_win,
            belief,
            oracle_win,
            timing,
        })
    }
}
