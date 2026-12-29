// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// End-to-end native Apple Silicon Metal forward pass for `RetaimNetV9` (`v9.0-gts-core`):
//   - Baked `GTS-IR-Net` semantics (optional; default OFF in Arm B / locked `v9-Deep`; 0.000 ms GNN overhead).
//   - Baked FP32 radial soft-cap on `id_emb.weight` (applied once on load if `!id_emb_baked`).
//   - `SheafEquipRestriction` + `FullBus96Pass` (`96 -> 32-ch -> Core 32` with `prio_96`).
//   - `R0-DeckCompiler`: 6-char `R0HyperNet` + 1-hop 30x32 Deck Bus + 4x30 cross-attention
//     + `z_speed[64]`, with `(chars[6], deck[30])` matchup caching (0 dispatches on hit!).
//   - `v9-Deep`: explicit `L=8` `3C+4S+8F` schedule (+ optional Kimi Block-Delta `AttnRes (G=4)`, default OFF in locked `v9-Deep`).
//   - GEMM-fused `ADT([GLOBAL_CLS, z_speed])` FFN modulation in `[0.5, 1.5]`.
//
// Executes an entire batch (`B = 1..=128`, `MAX_METAL_BATCH`) inside a SINGLE `MTLCommandBuffer` using a
// persistent bump-allocated Unified Memory `SharedArena`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use half::f16;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, BUS96_PRIO_FEAT, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS,
    DENSE_VOCAB_SIZE, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, STATIC_SEM_DIM, VOCAB_SIZE,
    build_dense_to_vocab_lut,
};
use retaim_core::encoder_v10::BUS96_PRIO_FEAT_V10;
use retaim_core::v2::gts_bus::{GTS_BUS_DIM, build_gts_bus_v9_tables, build_gts_bus_v10_tables};

use crate::engine::{
    ARENA_ALIGN_BYTES, ArenaSlice, BatchTiming, BufferView, ComputeBatch, GemmConfig, MetalEngine,
    Pointer5BankConfig, RmsNormConfig, SdpaConfig, SdpaMaskMode, SharedArena, SharedBuffer,
};
use crate::error::MetalError;
use crate::model_v6::{
    CHAR_EQUIP_IN_DIM, CrossAttnWeights, EMB_DIM, FfnWeights, ForwardMode, HEAD_META_DIM,
    HybridBlockWeights, MAX_METAL_BATCH, MY_HANDS_LEN, MetalForwardResult, OracleCriticWeights,
    PTR_CTX_LEN, PTR_DIM, REGISTER_TOK_IDX, ResReLuSqWeights, SelfAttnWeights, TOKEN_IN_DIM,
    TOKEN_IN_PADDED_DIM, TOTAL_CHARS_LEN, concat_buffers, layer_schedule, pad_f16_rows,
    take_tensor, take_tensor_any_rows,
};
use crate::model_v7::{hcat_f16_cols, split_f16_cols};
use crate::weights::{CheckpointMetadata, MappedCheckpoint, MetalWeightStore, WeightDType};

pub const R0_SPEED_DIM: usize = 64;
pub const R0_DECK_BUS_DIM: usize = 64;
pub const R0_DECK_QUERIES: usize = 4;
pub const MY_DECK_TOK_IDX: usize = retaim_core::encoder::MY_DECK_TOK_IDX;
pub const MY_DECK_SLOTS: usize = retaim_core::encoder::MY_DECK_SLOTS;

// 10 active blind KOTH rooms * (1 own + 32 opp particles) = 330 distinct keys;
// 2048 prevents FIFO thrashing using a single contiguous 256B-aligned SharedBuffer slab
// (~12.5 MiB total at D=384, replacing 8,192 separate MTLBuffers / ~128 MiB page-aligned).
const MAX_R0_V9_CACHE_ENTRIES: usize = 2048;
const MAX_ATTNRES_SLOTS: usize = 16;

const V9_DEEP_L8_SCHEDULE: [(bool, bool); 8] = [
    (true, true),   // L0 [CSF]
    (false, false), // L1 [F]
    (false, true),  // L2 [SF]
    (true, false),  // L3 [CF]
    (false, true),  // L4 [SF]
    (false, false), // L5 [F]
    (true, false),  // L6 [CF]
    (false, true),  // L7 [SF]
];

/// Explicit `3C+5S+10F` schedule for `RetaimNetV9` (`L=10`), lockstep with `model_v9.py`.
const V9_DEEP_L10_SCHEDULE: [(bool, bool); 10] = [
    (true, true),   // L0 [CSF]
    (false, false), // L1 [F]
    (false, true),  // L2 [SF]
    (true, false),  // L3 [CF]
    (false, true),  // L4 [SF]
    (false, false), // L5 [F]
    (false, true),  // L6 [SF]
    (true, false),  // L7 [CF]
    (false, false), // L8 [F]
    (false, true),  // L9 [SF]
];

/// Layer attention schedule for `RetaimNetV9` (explicit `3C+4S+8F` for `L=8`, `3C+5S+10F` for `L=10`).
#[inline]
pub fn layer_schedule_v9(layer: usize, n_layers: usize) -> (bool, bool) {
    if n_layers == 8 {
        V9_DEEP_L8_SCHEDULE[layer]
    } else if n_layers == 10 {
        V9_DEEP_L10_SCHEDULE[layer]
    } else {
        layer_schedule(layer, n_layers)
    }
}

/// Apply FP32 radial soft-cap row-wise: `w[r] *= 1 / sqrt(1 + ||w[r]||^2 / radius^2)`.
pub(crate) fn apply_radial_soft_cap_f32(w: &mut [f32], rows: usize, dim: usize, radius: f32) {
    if radius <= 0.0 {
        return;
    }
    let inv_r2 = 1.0f32 / (radius * radius);
    for r in 0..rows {
        let row = &mut w[r * dim..(r + 1) * dim];
        let norm_sq: f32 = row.iter().map(|&v| v * v).sum();
        let scale = (1.0f32 + norm_sq * inv_r2).sqrt().recip();
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
}

fn matmul_f32_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let ar = &a[r * k..(r + 1) * k];
        for c in 0..n {
            let bc = &b[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc = ar[j].mul_add(bc[j], acc);
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn rms_norm_rows_f32(x: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean_sq = xr.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = (mean_sq + eps).sqrt().recip();
        let or = &mut out[r * dim..(r + 1) * dim];
        for j in 0..dim {
            or[j] = xr[j] * inv;
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct R0V9CacheKey {
    chars: [u16; TOTAL_CHARS_LEN],
    deck: [u16; MY_DECK_SLOTS],
}

#[derive(Clone, Copy, Debug)]
struct R0V9SlabLayout {
    cap: usize,
    zc_off: usize,
    zc_bytes: usize,
    zm_off: usize,
    zm_bytes: usize,
    zd_off: usize,
    zd_bytes: usize,
    zs_off: usize,
    zs_bytes: usize,
    slot_stride: usize,
}

impl R0V9SlabLayout {
    fn new(cap: usize, d_model: usize) -> Self {
        let align = |n: usize| (n + ARENA_ALIGN_BYTES - 1) & !(ARENA_ALIGN_BYTES - 1);
        let zc_bytes = TOTAL_CHARS_LEN * d_model * 2;
        let zm_bytes = d_model * 2;
        let zd_bytes = d_model * 2;
        let zs_bytes = R0_SPEED_DIM * 2;
        let zc_off = 0;
        let zm_off = zc_off + align(zc_bytes);
        let zd_off = zm_off + align(zm_bytes);
        let zs_off = zd_off + align(zd_bytes);
        let slot_stride = zs_off + align(zs_bytes);
        Self {
            cap,
            zc_off,
            zc_bytes,
            zm_off,
            zm_bytes,
            zd_off,
            zd_bytes,
            zs_off,
            zs_bytes,
            slot_stride,
        }
    }

    #[inline]
    fn total_bytes(&self) -> usize {
        self.cap
            .checked_mul(self.slot_stride)
            .expect("R0V9SlabLayout total_bytes overflow")
    }

    #[inline]
    fn field_range(&self, slot: usize, field_off: usize, field_bytes: usize) -> (usize, usize) {
        let start = slot * self.slot_stride + field_off;
        (start, start + field_bytes)
    }
}

struct R0V9CacheSlab {
    layout: R0V9SlabLayout,
    buffer: SharedBuffer,
    free_slots: Vec<usize>,
    next_slot: usize,
}

impl R0V9CacheSlab {
    fn new(engine: &MetalEngine, cap: usize, d_model: usize) -> Result<Self, MetalError> {
        let layout = R0V9SlabLayout::new(cap, d_model);
        let buffer = engine.alloc_shared(layout.total_bytes())?;
        Ok(Self {
            layout,
            buffer,
            free_slots: Vec::new(),
            next_slot: 0,
        })
    }

    fn reset(&mut self) {
        self.free_slots.clear();
        self.next_slot = 0;
    }

    fn alloc_or_evict_slot(
        &mut self,
        map: &mut HashMap<R0V9CacheKey, usize>,
        order: &mut VecDeque<R0V9CacheKey>,
        pinned: Option<&HashSet<R0V9CacheKey>>,
    ) -> Option<usize> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if self.next_slot < self.layout.cap {
            let slot = self.next_slot;
            self.next_slot += 1;
            return Some(slot);
        }
        let mut rotations = 0usize;
        while let Some(old_key) = order.pop_front() {
            if pinned.is_some_and(|p| p.contains(&old_key)) {
                order.push_back(old_key);
                rotations += 1;
                if rotations >= order.len() {
                    return None;
                }
                continue;
            }
            if let Some(evicted_slot) = map.remove(&old_key) {
                return Some(evicted_slot);
            }
        }
        None
    }

    #[inline]
    fn release_slot(&mut self, slot: usize) {
        debug_assert!(slot < self.layout.cap);
        self.free_slots.push(slot);
    }

    #[inline]
    fn views(
        &self,
        slot: usize,
    ) -> Result<
        (
            BufferView<'_>,
            BufferView<'_>,
            BufferView<'_>,
            BufferView<'_>,
        ),
        MetalError,
    > {
        let l = self.layout;
        let base = slot * l.slot_stride;
        Ok((
            self.buffer.subview(base + l.zc_off, l.zc_bytes)?,
            self.buffer.subview(base + l.zm_off, l.zm_bytes)?,
            self.buffer.subview(base + l.zd_off, l.zd_bytes)?,
            self.buffer.subview(base + l.zs_off, l.zs_bytes)?,
        ))
    }

    #[inline]
    fn write_entry(&mut self, slot: usize, zc: &[u8], zm: &[u8], zd: &[u8], zs: &[u8]) {
        let l = self.layout;
        let dst = self.buffer.as_bytes_mut();
        let (s, e) = l.field_range(slot, l.zc_off, l.zc_bytes);
        dst[s..e].copy_from_slice(zc);
        let (s, e) = l.field_range(slot, l.zm_off, l.zm_bytes);
        dst[s..e].copy_from_slice(zm);
        let (s, e) = l.field_range(slot, l.zd_off, l.zd_bytes);
        dst[s..e].copy_from_slice(zd);
        let (s, e) = l.field_range(slot, l.zs_off, l.zs_bytes);
        dst[s..e].copy_from_slice(zs);
    }
}

struct SheafEquipWeightsV9 {
    w_r_h: SharedBuffer, // [D, D]
    w_ev: SharedBuffer,  // [2*D, 96]
}

enum EquipWeightsV9 {
    Sheaf(SheafEquipWeightsV9),
    MeanLinear(SharedBuffer), // [D, 96]
}

struct FullBus96Weights {
    d_bus: usize,
    bus_in_w: SharedBuffer,   // [d_bus, D]
    bus_out_w: SharedBuffer,  // [D, d_bus]
    bus_gate_w: SharedBuffer, // [32, D]
    bus_gate_b: SharedBuffer, // [32]
    prio_96: SharedBuffer,    // [96, d_bus] precomputed FP32 -> FP16
}

struct R0CharBlockWeights {
    qkv: SharedBuffer,
    self_gate: SharedBuffer,
    o_proj: SharedBuffer,
    ffn: FfnWeights,
}

struct R0DeckCompilerWeights {
    d_m: usize,
    n_heads: usize,
    // 6-char R0HyperNet
    id_sem_proj_w: SharedBuffer,
    char_pos_emb_w: SharedBuffer,
    blocks: Vec<R0CharBlockWeights>,
    out_char_proj_w: SharedBuffer,
    out_matchup_proj_w: SharedBuffer,
    out_matchup_proj_b: SharedBuffer,
    // Deck Bus + 4x30 Cross-Attention
    deck_in_proj_w: SharedBuffer,
    deck_bus_in_w: SharedBuffer,
    deck_bus_gate_w: SharedBuffer,
    deck_bus_gate_b: SharedBuffer,
    deck_bus_out_w: SharedBuffer,
    deck_kv_proj_w: SharedBuffer,
    deck_attn_o_w: SharedBuffer,
    deck_out_proj_w: SharedBuffer,
    deck_matchup_proj_w: SharedBuffer,
    speed_proj_w: SharedBuffer,
    speed_proj_b: SharedBuffer,
    deck_q_const_f16: Vec<f16>,    // [4 * d_m]
    deck_gate_const_f16: Vec<f16>, // [4 * n_heads]
}

struct AdtWeightsV9 {
    n_modes: usize,
    router_w: SharedBuffer,    // [M, D + 64]
    router_b: SharedBuffer,    // [M]
    mod_fused_w: SharedBuffer, // [L * D, M]
}

struct BlockAttnResWeights {
    group_size: usize,
    max_slots: usize,
    depth_queries: SharedBuffer, // [L - 1, D]
    out_query: SharedBuffer,     // [D]
}

struct V9Weights {
    vocab_clamped: usize,
    d_pwin: usize,
    // Static LUTs & baked semantics
    dense_to_vocab_cpu: Vec<i32>,
    dense_to_vocab: SharedBuffer,
    gts_sem: SharedBuffer,
    bus_prod: Option<SharedBuffer>,
    bus_cons: Option<SharedBuffer>,
    // Input / Embedding
    id_emb_w: SharedBuffer,
    equip_slot_emb_w: SharedBuffer,
    sheaf_equip: EquipWeightsV9,
    deck_simple_fc_w: Option<SharedBuffer>,
    full_bus96: Option<FullBus96Weights>,
    r0_compiler: Option<R0DeckCompilerWeights>,
    adt: Option<AdtWeightsV9>,
    block_attnres: Option<BlockAttnResWeights>,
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

fn required_arena_bytes_v9(meta: &CheckpointMetadata, max_batch: usize) -> usize {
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
    let v9 = meta.v9.as_ref();
    let priv_dim = meta.privileged_dim();
    let d_bus = (d / 2).max(16);
    let r0_d = v9.map_or(192, |v| v.r0_d_model);
    let r0_h = v9.map_or(4, |v| v.r0_n_heads);
    let max_slots = if let Some(v) = v9
        && v.use_block_attnres
        && l >= 2
    {
        let gs = (l / v.attnres_groups.max(1)).max(1);
        (l / gs) + 2
    } else {
        0
    };
    let align = |n: usize| (n + ARENA_ALIGN_BYTES - 1) & !(ARENA_ALIGN_BYTES - 1);

    let f32_bytes = align(b * ACTOR_OBS_DIM * 4)
        + align(b * NUM_ENTITY_TOKENS * 4)
        + align(b * CHAR_EQUIP_SLOTS * 4)
        + align(b * MY_DECK_SLOTS * 4)
        + align(b * ACTION_SPACE_SIZE * 4)
        + align(b * priv_dim * 4)
        + align(b * ACTION_SPACE_SIZE * 4)
        + align(b * 4)
        + align(b * priv_dim * 4)
        + align(b * 4);

    let f16_base = align(b * GLOBAL_FEAT_DIM * 2)
        + align(b * NUM_ENTITY_TOKENS * TOKEN_IN_PADDED_DIM * 2)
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
        + align(b * (d + priv_dim) * 2)
        + align(b * 2 * d * 2)
        + align(b * MY_HANDS_LEN * PTR_DIM * 2)
        + align(b * 20 * PTR_DIM * 2)
        + align(b * PTR_DIM * 2)
        + align(b * 5 * PTR_DIM * 2)
        + align(b * MY_HANDS_LEN * 5 * 2);

    let f16_v9 = align(b * CHAR_EQUIP_SLOTS * CHAR_EQUIP_IN_DIM * 2)
        + align(b * MY_DECK_SLOTS * 4)
        + align(b * CHAR_EQUIP_IN_DIM * 2)
        + align(b * d * 2)
        + align(b * CHAR_EQUIP_SLOTS * 2)
        + align(b * TOTAL_CHARS_LEN * d * 2) * 2
        + align(b * CHAR_EQUIP_SLOTS * 2 * d * 2)
        // R0 char compiler
        + align(b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM * 2)
        + align(b * TOTAL_CHARS_LEN * r0_d * 2) * 4
        + align(b * TOTAL_CHARS_LEN * 3 * r0_d * 2)
        + align(b * TOTAL_CHARS_LEN * r0_h * 2)
        + align(b * TOTAL_CHARS_LEN * 4 * r0_d * 2)
        + align(b * TOTAL_CHARS_LEN * 2 * r0_d * 2)
        + align(b * (2 * r0_d).max(d) * 2)
        + align(b * TOTAL_CHARS_LEN * d * 2)
        + align(b * d * 2) * 3 // z_chars_matchup, z_matchup, z_deck
        + align(b * R0_SPEED_DIM * 2)
        // R0 deck bus + 4x30 cross-attention
        + align(b * MY_DECK_SLOTS * CHAR_EQUIP_IN_DIM * 2)
        + align(b * MY_DECK_SLOTS * 2) * 2 // deck_present, deck_bias
        + align(b * 2) // has_deck
        + align(b * MY_DECK_SLOTS * 4) // deck_vocab
        + align(b * MY_DECK_SLOTS * r0_d * 2) * 4 // d_lin, d_a, d_b, d_norm
        + align(b * MY_DECK_SLOTS * R0_DECK_BUS_DIM * 2) * 2 // db_v, db_read
        + align(b * MY_DECK_SLOTS * GTS_BUS_DIM * 2) // db_gate
        + align(b * MY_DECK_SLOTS * 2 * r0_d * 2) // d_kv
        + align(b * R0_DECK_QUERIES * r0_d * 2) * 3 // d_q_rep, d_attn, d_o
        + align(b * R0_DECK_QUERIES * r0_h * 2) // d_gate_rep
        // FullBus96
        + align(b * CORE_TOKENS * d_bus * 2) * 2
        + align(b * CONTEXT_TOKENS * d_bus * 2)
        + align(b * CORE_TOKENS * GTS_BUS_DIM * 2)
        // ADT
        + align(l * b * d * 2)
        // BlockAttnRes bank
        + align(max_slots * b * CORE_TOKENS * d * 2);

    f32_bytes + f16_base + f16_v9 + 4 * 1024 * 1024
}

fn load_r0_deck_compiler_weights(
    engine: &MetalEngine,
    mapped: &MappedCheckpoint,
    store: &mut MetalWeightStore,
    d_out: usize,
    d_m: usize,
    n_heads: usize,
    n_layers: usize,
    relu_sq: bool,
) -> Result<R0DeckCompilerWeights, MetalError> {
    let pfx = "r0_compiler.char_compiler";
    let id_proj = take_tensor(store, &format!("{pfx}.id_proj.weight"), &[d_m, EMB_DIM])?;
    let sem_proj = take_tensor(
        store,
        &format!("{pfx}.sem_proj.weight"),
        &[d_m, STATIC_SEM_DIM],
    )?;
    let id_sem_proj_w = hcat_f16_cols(engine, &id_proj, &sem_proj, d_m, EMB_DIM, STATIC_SEM_DIM)?;
    let char_pos_emb_w = take_tensor(
        store,
        &format!("{pfx}.char_pos_emb.weight"),
        &[TOTAL_CHARS_LEN, d_m],
    )?;

    let d_ff = d_m * 2;
    let mut blocks = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let qkv = take_tensor(
            store,
            &format!("{pfx}.blocks.{i}.qkv.weight"),
            &[3 * d_m, d_m],
        )?;
        let self_gate = take_tensor(
            store,
            &format!("{pfx}.blocks.{i}.self_gate.weight"),
            &[n_heads, d_m],
        )?;
        let o_proj = take_tensor(
            store,
            &format!("{pfx}.blocks.{i}.o_proj.weight"),
            &[d_m, d_m],
        )?;
        let ffn = if relu_sq {
            FfnWeights::ReLuSq {
                fc1: take_tensor(
                    store,
                    &format!("{pfx}.blocks.{i}.relu_fc1.weight"),
                    &[d_ff, d_m],
                )?,
                fc2: take_tensor(
                    store,
                    &format!("{pfx}.blocks.{i}.relu_fc2.weight"),
                    &[d_m, d_ff],
                )?,
                d_ff,
            }
        } else {
            FfnWeights::SwiGlu {
                gate_up: take_tensor(
                    store,
                    &format!("{pfx}.blocks.{i}.gate_up.weight"),
                    &[2 * d_ff, d_m],
                )?,
                down: take_tensor(
                    store,
                    &format!("{pfx}.blocks.{i}.down.weight"),
                    &[d_m, d_ff],
                )?,
                d_ff,
            }
        };
        blocks.push(R0CharBlockWeights {
            qkv,
            self_gate,
            o_proj,
            ffn,
        });
    }

    let out_char_proj_w =
        take_tensor(store, &format!("{pfx}.out_char_proj.weight"), &[d_out, d_m])?;
    let out_matchup_proj_w = take_tensor(
        store,
        &format!("{pfx}.out_matchup_proj.weight"),
        &[d_out, 2 * d_m],
    )?;
    let out_matchup_proj_b = take_tensor(store, &format!("{pfx}.out_matchup_proj.bias"), &[d_out])?;

    let deck_in_proj_w = take_tensor(
        store,
        "r0_compiler.deck_in_proj.weight",
        &[d_m, CHAR_EQUIP_IN_DIM],
    )?;
    let deck_bus_in_w = take_tensor(
        store,
        "r0_compiler.deck_bus_in.weight",
        &[R0_DECK_BUS_DIM, d_m],
    )?;
    let deck_bus_gate_w = take_tensor(
        store,
        "r0_compiler.deck_bus_gate.weight",
        &[GTS_BUS_DIM, d_m],
    )?;
    let deck_bus_gate_b = take_tensor(store, "r0_compiler.deck_bus_gate.bias", &[GTS_BUS_DIM])?;
    let deck_bus_out_w = take_tensor(
        store,
        "r0_compiler.deck_bus_out.weight",
        &[d_m, R0_DECK_BUS_DIM],
    )?;
    let deck_kv_proj_w = take_tensor(store, "r0_compiler.deck_kv_proj.weight", &[2 * d_m, d_m])?;
    let deck_attn_o_w = take_tensor(store, "r0_compiler.deck_attn_o.weight", &[d_m, d_m])?;
    let deck_out_proj_w = take_tensor(
        store,
        "r0_compiler.deck_out_proj.weight",
        &[d_out, R0_DECK_QUERIES * d_m],
    )?;
    let deck_matchup_proj_w = take_tensor(
        store,
        "r0_compiler.deck_matchup_proj.weight",
        &[d_out, d_out],
    )?;
    let speed_proj_w = take_tensor(
        store,
        "r0_compiler.speed_proj.weight",
        &[R0_SPEED_DIM, 2 * d_out],
    )?;
    let speed_proj_b = take_tensor(store, "r0_compiler.speed_proj.bias", &[R0_SPEED_DIM])?;

    // Exact FP32 precomputation of constant query projections (`deck_queries` is static at inference).
    let (dq_shape, dq_f32) = mapped.read_tensor_f32("r0_compiler.deck_queries")?;
    if dq_shape != [R0_DECK_QUERIES, d_m] {
        return Err(MetalError::InvalidDimensions(format!(
            "r0_compiler.deck_queries shape {dq_shape:?} != [{R0_DECK_QUERIES}, {d_m}]"
        )));
    }
    let (dqp_shape, dqp_f32) = mapped.read_tensor_f32("r0_compiler.deck_q_proj.weight")?;
    if dqp_shape != [d_m, d_m] {
        return Err(MetalError::InvalidDimensions(format!(
            "r0_compiler.deck_q_proj.weight shape {dqp_shape:?} != [{d_m}, {d_m}]"
        )));
    }
    let (dag_shape, dag_f32) = mapped.read_tensor_f32("r0_compiler.deck_attn_gate.weight")?;
    if dag_shape != [n_heads, d_m] {
        return Err(MetalError::InvalidDimensions(format!(
            "r0_compiler.deck_attn_gate.weight shape {dag_shape:?} != [{n_heads}, {d_m}]"
        )));
    }
    let hq_f32 = rms_norm_rows_f32(&dq_f32, R0_DECK_QUERIES, d_m, 1e-5);
    let deck_q_const_f16: Vec<f16> = matmul_f32_nt(&hq_f32, &dqp_f32, R0_DECK_QUERIES, d_m, d_m)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let deck_gate_const_f16: Vec<f16> =
        matmul_f32_nt(&hq_f32, &dag_f32, R0_DECK_QUERIES, n_heads, d_m)
            .into_iter()
            .map(f16::from_f32)
            .collect();

    Ok(R0DeckCompilerWeights {
        d_m,
        n_heads,
        id_sem_proj_w,
        char_pos_emb_w,
        blocks,
        out_char_proj_w,
        out_matchup_proj_w,
        out_matchup_proj_b,
        deck_in_proj_w,
        deck_bus_in_w,
        deck_bus_gate_w,
        deck_bus_gate_b,
        deck_bus_out_w,
        deck_kv_proj_w,
        deck_attn_o_w,
        deck_out_proj_w,
        deck_matchup_proj_w,
        speed_proj_w,
        speed_proj_b,
        deck_q_const_f16,
        deck_gate_const_f16,
    })
}

#[derive(Clone, Copy)]
struct R0ArenaScratch {
    r0_b: u32,
    in_tok_opt: Option<ArenaSlice>,
    in_deck: ArenaSlice,
    r0_in: ArenaSlice,
    r0_h_a: ArenaSlice,
    r0_h_b: ArenaSlice,
    r0_norm: ArenaSlice,
    r0_qkv: ArenaSlice,
    r0_gate: ArenaSlice,
    r0_attn: ArenaSlice,
    r0_ff1: ArenaSlice,
    r0_ff2: ArenaSlice,
    r0_pooled: ArenaSlice,
    r0_zc_arena: Option<ArenaSlice>,
    r0_zcm: ArenaSlice,
    r0_zm_arena: Option<ArenaSlice>,
    r0_zd_arena: Option<ArenaSlice>,
    r0_zs_arena: Option<ArenaSlice>,
    deck_in: ArenaSlice,
    deck_present: ArenaSlice,
    deck_bias: ArenaSlice,
    has_deck: ArenaSlice,
    deck_vocab: ArenaSlice,
    d_lin: ArenaSlice,
    d_a: ArenaSlice,
    d_b: ArenaSlice,
    d_norm: ArenaSlice,
    db_v: ArenaSlice,
    db_gate: ArenaSlice,
    db_read: ArenaSlice,
    d_kv: ArenaSlice,
    d_q_rep: ArenaSlice,
    d_gate_rep: ArenaSlice,
    d_attn: ArenaSlice,
    d_o: ArenaSlice,
}

/// End-to-end native Apple Silicon Metal `RetaimNetV9` (`v9.0-gts-core`) inference model.
pub struct MetalRetaimV9 {
    engine: MetalEngine,
    metadata: CheckpointMetadata,
    weights: V9Weights,
    r0_cache_enabled: bool,
    r0_slab: Option<R0V9CacheSlab>,
    r0_cache: HashMap<R0V9CacheKey, usize>,
    r0_cache_order: VecDeque<R0V9CacheKey>,
}

impl MetalRetaimV9 {
    /// Load any fail-closed validated PyTorch `.safetensors` `RetaimNetV9` checkpoint onto Metal.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, MetalError> {
        let mapped = MappedCheckpoint::open(path)?;
        Self::from_mapped(&mapped)
    }

    /// Construct a `MetalRetaimV9` directly from an already-opened [`MappedCheckpoint`].
    pub(crate) fn from_mapped(mapped: &MappedCheckpoint) -> Result<Self, MetalError> {
        let meta = mapped.metadata().clone();
        let v9 = meta.v9.as_ref().ok_or_else(|| {
            MetalError::MetadataValidation(format!(
                "MetalRetaimV9 requires a v9 checkpoint, got `arch={}`",
                meta.arch
            ))
        })?;

        let d = meta.d_model;
        let h = meta.heads;
        let d_head = d / h;
        if !d.is_multiple_of(4) || d > 1024 || d_head == 0 || d_head > 64 {
            return Err(MetalError::InvalidDimensions(format!(
                "MetalRetaimV9 requires d_model % 4 == 0, d_model <= 1024, and 1 <= d_head <= 64 (got d={d}, h={h}, d_head={d_head})"
            )));
        }
        if v9.use_r0_deck_compiler {
            let r0_dh = v9.r0_d_model / v9.r0_n_heads;
            if !v9.r0_d_model.is_multiple_of(4) || r0_dh == 0 || r0_dh > 64 {
                return Err(MetalError::InvalidDimensions(format!(
                    "MetalRetaimV9 R0DeckCompiler requires r0_d_model % 4 == 0 and 1 <= r0_d_head <= 64 (got d_m={}, h={}, dh={r0_dh})",
                    v9.r0_d_model, v9.r0_n_heads
                )));
            }
        }
        if v9.use_adt_modes && v9.adt_num_modes > 32 {
            return Err(MetalError::InvalidDimensions(format!(
                "MetalRetaimV9 ADT requires adt_num_modes <= 32, got {}",
                v9.adt_num_modes
            )));
        }
        if v9.use_block_attnres && meta.layers >= 2 {
            let gs = (meta.layers / v9.attnres_groups.max(1)).max(1);
            let max_slots = (meta.layers / gs) + 2;
            if max_slots > MAX_ATTNRES_SLOTS {
                return Err(MetalError::InvalidDimensions(format!(
                    "MetalRetaimV9 BlockAttnRes requires max_slots <= {MAX_ATTNRES_SLOTS}, got {max_slots}"
                )));
            }
        }

        let arena_bytes = required_arena_bytes_v9(&meta, MAX_METAL_BATCH);
        let engine = MetalEngine::with_arena_bytes(arena_bytes)?;
        let mut store = mapped.upload_all_to_metal(&engine, WeightDType::F16)?;

        let dense_lut_i32 = build_dense_to_vocab_lut();
        let dense_to_vocab = engine.upload_i32(&dense_lut_i32)?;

        // Baked `GTS-IR-Net` semantics table (`gts_sem.weight`), never static table!
        let (gts_rows, gts_sem) =
            take_tensor_any_rows(&mut store, "gts_sem.weight", STATIC_SEM_DIM)?;

        // Apply FP32 radial soft-cap on `id_emb.weight` once on load when unbaked.
        let (id_rows, id_emb_w) = if !v9.id_emb_baked && v9.id_soft_cap_radius > 0.0 {
            let (id_shape, mut id_f32) = mapped.read_tensor_f32("id_emb.weight")?;
            if id_shape.len() != 2 || id_shape[1] != EMB_DIM {
                return Err(MetalError::InvalidDimensions(format!(
                    "id_emb.weight shape {id_shape:?} != [V, {EMB_DIM}]"
                )));
            }
            let rows = id_shape[0];
            apply_radial_soft_cap_f32(&mut id_f32, rows, EMB_DIM, v9.id_soft_cap_radius);
            let id_f16: Vec<f16> = id_f32.into_iter().map(f16::from_f32).collect();
            store.tensors.remove("id_emb.weight");
            (rows, engine.upload_f16(&id_f16)?)
        } else {
            take_tensor_any_rows(&mut store, "id_emb.weight", EMB_DIM)?
        };
        let vocab_clamped = id_rows.min(gts_rows).min(VOCAB_SIZE);
        let equip_slot_emb_w = take_tensor(&mut store, "equip_slot_emb.weight", &[4, EMB_DIM])?;

        let (bus_prod, bus_cons) = if v9.use_full_bus96 || v9.use_r0_deck_compiler {
            let (prod_f32, cons_f32) = if v9.use_v10_bus_tables {
                build_gts_bus_v10_tables()
            } else {
                build_gts_bus_v9_tables()
            };
            let prod_f16: Vec<f16> = prod_f32.into_iter().map(f16::from_f32).collect();
            let cons_f16: Vec<f16> = cons_f32.into_iter().map(f16::from_f32).collect();
            (
                Some(engine.upload_f16(&prod_f16)?),
                Some(engine.upload_f16(&cons_f16)?),
            )
        } else {
            (None, None)
        };

        // Equipment fusion (`SheafEquipRestriction` vs Arm B masked-mean `char_equip_fc`)
        let sheaf_equip = if v9.use_sheaf_equip {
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
            EquipWeightsV9::Sheaf(SheafEquipWeightsV9 { w_r_h, w_ev })
        } else {
            let fc_w = take_tensor(&mut store, "char_equip_fc.weight", &[d, CHAR_EQUIP_IN_DIM])?;
            EquipWeightsV9::MeanLinear(fc_w)
        };

        let deck_simple_fc_w = if v9.use_simple_deck_pool {
            Some(take_tensor(
                &mut store,
                "deck_simple_fc.weight",
                &[d, CHAR_EQUIP_IN_DIM],
            )?)
        } else {
            None
        };

        // FullBus96
        let full_bus96 = if v9.use_full_bus96 {
            let d_bus = (d / 2).max(16);
            let bus_in_w = take_tensor(&mut store, "full_bus96.bus_in.weight", &[d_bus, d])?;
            let bus_out_w = take_tensor(&mut store, "full_bus96.bus_out.weight", &[d, d_bus])?;
            let bus_gate_w =
                take_tensor(&mut store, "full_bus96.bus_gate.weight", &[GTS_BUS_DIM, d])?;
            let bus_gate_b = take_tensor(&mut store, "full_bus96.bus_gate.bias", &[GTS_BUS_DIM])?;
            let (pp_shape, pp_f32) = mapped.read_tensor_f32("full_bus96.bus_prio_proj.weight")?;
            if pp_shape != [d_bus, 3] {
                return Err(MetalError::InvalidDimensions(format!(
                    "full_bus96.bus_prio_proj.weight shape {pp_shape:?} != [{d_bus}, 3]"
                )));
            }
            let prio_src = if v9.schema_version == 10 {
                &BUS96_PRIO_FEAT_V10
            } else {
                &BUS96_PRIO_FEAT
            };
            let prio_96_f16: Vec<f16> =
                matmul_f32_nt(prio_src, &pp_f32, NUM_ENTITY_TOKENS, d_bus, 3)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
            let prio_96 = engine.upload_f16(&prio_96_f16)?;
            store.tensors.remove("full_bus96.bus_prio_proj.weight");
            Some(FullBus96Weights {
                d_bus,
                bus_in_w,
                bus_out_w,
                bus_gate_w,
                bus_gate_b,
                prio_96,
            })
        } else {
            None
        };

        // R0-DeckCompiler
        let r0_compiler = if v9.use_r0_deck_compiler {
            let loaded = load_r0_deck_compiler_weights(
                &engine,
                mapped,
                &mut store,
                d,
                v9.r0_d_model,
                v9.r0_n_heads,
                v9.r0_n_layers,
                meta.relu_sq,
            )?;
            for consumed in [
                "r0_compiler.deck_queries",
                "r0_compiler.deck_q_proj.weight",
                "r0_compiler.deck_attn_gate.weight",
            ] {
                store.tensors.remove(consumed);
            }
            Some(loaded)
        } else {
            None
        };

        // GEMM-fused ADT([cls, z_speed])
        let adt = if v9.use_adt_modes {
            let n_modes = v9.adt_num_modes;
            let router_w = take_tensor(
                &mut store,
                "adt_mode_router.weight",
                &[n_modes, d + R0_SPEED_DIM],
            )?;
            let router_b = take_tensor(&mut store, "adt_mode_router.bias", &[n_modes])?;
            let mod_fused_w = take_tensor(
                &mut store,
                "adt_mod_fused.weight",
                &[meta.layers * d, n_modes],
            )?;
            Some(AdtWeightsV9 {
                n_modes,
                router_w,
                router_b,
                mod_fused_w,
            })
        } else {
            None
        };

        // Kimi Block-Delta AttnRes
        let block_attnres = if v9.use_block_attnres && meta.layers >= 2 {
            let group_size = (meta.layers / v9.attnres_groups.max(1)).max(1);
            let max_slots = (meta.layers / group_size) + 2;
            let depth_queries = take_tensor(
                &mut store,
                "block_attnres.depth_queries",
                &[meta.layers - 1, d],
            )?;
            let out_query = take_tensor(&mut store, "block_attnres.out_query", &[d])?;
            Some(BlockAttnResWeights {
                group_size,
                max_slots,
                depth_queries,
                out_query,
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
            let (has_cross, has_self) = layer_schedule_v9(i, meta.layers);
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

        let priv_dim = meta.privileged_dim();
        let belief_fc1_w = take_tensor(&mut store, "belief_fc1.weight", &[d, d])?;
        let belief_fc1_b = take_tensor(&mut store, "belief_fc1.bias", &[d])?;
        let belief_fc2_w = take_tensor(&mut store, "belief_fc2.weight", &[priv_dim, d])?;
        let belief_fc2_b = take_tensor(&mut store, "belief_fc2.bias", &[priv_dim])?;

        let oracle = if store.tensors.contains_key("critic_fc1.weight") {
            let critic_fc1_w = take_tensor(&mut store, "critic_fc1.weight", &[d, d + priv_dim])?;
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
            .filter(|k| !is_v9_metal_allowed_unused_key(k))
            .cloned()
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            return Err(MetalError::InvalidDimensions(format!(
                "safetensors v9 unexpected unused tensors: {unexpected:?}"
            )));
        }

        let r0_slab = if r0_compiler.is_some() {
            Some(R0V9CacheSlab::new(&engine, MAX_R0_V9_CACHE_ENTRIES, d)?)
        } else {
            None
        };
        Ok(Self {
            engine,
            metadata: meta,
            weights: V9Weights {
                vocab_clamped,
                d_pwin,
                dense_to_vocab_cpu: dense_lut_i32,
                dense_to_vocab,
                gts_sem,
                bus_prod,
                bus_cons,
                id_emb_w,
                equip_slot_emb_w,
                sheaf_equip,
                deck_simple_fc_w,
                full_bus96,
                r0_compiler,
                adt,
                block_attnres,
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
            r0_slab,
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

    #[inline]
    pub fn set_r0_cache_enabled(&mut self, enabled: bool) {
        self.r0_cache_enabled = enabled;
    }

    #[inline]
    pub fn clear_r0_cache(&mut self) {
        self.r0_cache.clear();
        self.r0_cache_order.clear();
        if let Some(slab) = self.r0_slab.as_mut() {
            slab.reset();
        }
    }

    #[inline]
    pub fn r0_cache_len(&self) -> usize {
        self.r0_cache.len()
    }

    #[inline]
    fn cache_key_for_row(
        &self,
        token_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        row: usize,
    ) -> R0V9CacheKey {
        let max_dense = (DENSE_VOCAB_SIZE - 1) as i32;
        let max_vocab = (self.weights.vocab_clamped.saturating_sub(1)) as i32;
        let base_t = row * NUM_ENTITY_TOKENS;
        let mut chars = [0u16; TOTAL_CHARS_LEN];
        for (c, slot) in chars.iter_mut().enumerate() {
            let raw = token_ids[base_t + c].clamp(0, max_dense) as usize;
            *slot = self.weights.dense_to_vocab_cpu[raw].clamp(0, max_vocab) as u16;
        }
        let mut deck = [0u16; MY_DECK_SLOTS];
        if let Some(md) = my_deck_ids {
            let base_d = row * MY_DECK_SLOTS;
            for (s, slot) in deck.iter_mut().enumerate() {
                let raw = md[base_d + s].clamp(0, max_dense) as usize;
                *slot = self.weights.dense_to_vocab_cpu[raw].clamp(0, max_vocab) as u16;
            }
        }
        R0V9CacheKey { chars, deck }
    }

    #[inline]
    fn extract_homogeneous_key(
        &self,
        token_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        bsz: usize,
    ) -> Option<R0V9CacheKey> {
        if bsz == 0 {
            return None;
        }
        let key0 = self.cache_key_for_row(token_ids, my_deck_ids, 0);
        for b in 1..bsz {
            if self.cache_key_for_row(token_ids, my_deck_ids, b) != key0 {
                return None;
            }
        }
        Some(key0)
    }

    fn commit_r0_slot(&mut self, key: R0V9CacheKey, slot: usize) {
        if let std::collections::hash_map::Entry::Occupied(mut occupied) = self.r0_cache.entry(key)
        {
            let prev = occupied.insert(slot);
            if prev != slot
                && let Some(slab) = self.r0_slab.as_mut()
            {
                slab.release_slot(prev);
            }
            return;
        }
        self.r0_cache.insert(key, slot);
        self.r0_cache_order.push_back(key);
    }

    fn alloc_r0_scratch(
        arena: &mut SharedArena,
        r0_w: &R0DeckCompilerWeights,
        r0_b: usize,
        d: usize,
        alloc_outputs: bool,
    ) -> Result<R0ArenaScratch, MetalError> {
        let r0_d = r0_w.d_m;
        let r0_h = r0_w.n_heads;
        let sc = R0ArenaScratch {
            r0_b: r0_b as u32,
            in_tok_opt: None,
            in_deck: arena.alloc_i32(r0_b * MY_DECK_SLOTS)?,
            r0_in: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * CHAR_EQUIP_IN_DIM)?,
            r0_h_a: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?,
            r0_h_b: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?,
            r0_norm: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?,
            r0_qkv: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 3 * r0_d)?,
            r0_gate: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_h)?,
            r0_attn: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * r0_d)?,
            r0_ff1: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 4 * r0_d)?,
            r0_ff2: arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * 2 * r0_d)?,
            r0_pooled: arena.alloc_f16(r0_b * (2 * r0_d).max(d))?,
            r0_zc_arena: alloc_outputs
                .then(|| arena.alloc_f16(r0_b * TOTAL_CHARS_LEN * d))
                .transpose()?,
            r0_zcm: arena.alloc_f16(r0_b * d)?,
            r0_zm_arena: alloc_outputs
                .then(|| arena.alloc_f16(r0_b * d))
                .transpose()?,
            r0_zd_arena: alloc_outputs
                .then(|| arena.alloc_f16(r0_b * d))
                .transpose()?,
            r0_zs_arena: alloc_outputs
                .then(|| arena.alloc_f16(r0_b * R0_SPEED_DIM))
                .transpose()?,
            deck_in: arena.alloc_f16(r0_b * MY_DECK_SLOTS * CHAR_EQUIP_IN_DIM)?,
            deck_present: arena.alloc_f16(r0_b * MY_DECK_SLOTS)?,
            deck_bias: arena.alloc_f16(r0_b * MY_DECK_SLOTS)?,
            has_deck: arena.alloc_f16(r0_b)?,
            deck_vocab: arena.alloc_i32(r0_b * MY_DECK_SLOTS)?,
            d_lin: arena.alloc_f16(r0_b * MY_DECK_SLOTS * r0_d)?,
            d_a: arena.alloc_f16(r0_b * MY_DECK_SLOTS * r0_d)?,
            d_b: arena.alloc_f16(r0_b * MY_DECK_SLOTS * r0_d)?,
            d_norm: arena.alloc_f16(r0_b * MY_DECK_SLOTS * r0_d)?,
            db_v: arena.alloc_f16(r0_b * MY_DECK_SLOTS * R0_DECK_BUS_DIM)?,
            db_gate: arena.alloc_f16(r0_b * MY_DECK_SLOTS * GTS_BUS_DIM)?,
            db_read: arena.alloc_f16(r0_b * MY_DECK_SLOTS * R0_DECK_BUS_DIM)?,
            d_kv: arena.alloc_f16(r0_b * MY_DECK_SLOTS * 2 * r0_d)?,
            d_q_rep: arena.alloc_f16(r0_b * R0_DECK_QUERIES * r0_d)?,
            d_gate_rep: arena.alloc_f16(r0_b * R0_DECK_QUERIES * r0_h)?,
            d_attn: arena.alloc_f16(r0_b * R0_DECK_QUERIES * r0_d)?,
            d_o: arena.alloc_f16(r0_b * R0_DECK_QUERIES * r0_d)?,
        };
        // Stage constant query & gate projections `r0_b` times directly into Unified Memory.
        let q_len = r0_w.deck_q_const_f16.len();
        let g_len = r0_w.deck_gate_const_f16.len();
        for i in 0..r0_b {
            arena.buffer_mut().write_f16_at(
                sc.d_q_rep.offset_bytes + i * q_len * 2,
                &r0_w.deck_q_const_f16,
            )?;
            arena.buffer_mut().write_f16_at(
                sc.d_gate_rep.offset_bytes + i * g_len * 2,
                &r0_w.deck_gate_const_f16,
            )?;
        }
        Ok(sc)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_r0_deck_compiler(
        batch: &mut ComputeBatch<'_>,
        arena: &SharedArena,
        w: &V9Weights,
        r0_w: &R0DeckCompilerWeights,
        in_tok: ArenaSlice,
        tok_row_stride: u32,
        sc: R0ArenaScratch,
        d_u32: u32,
        vocab_clamped: u32,
        zc_out_view: BufferView<'_>,
        zm_out_view: BufferView<'_>,
        zd_out_view: BufferView<'_>,
        zs_out_view: BufferView<'_>,
    ) -> Result<(), MetalError> {
        let r0_b = sc.r0_b;
        let r0_d = r0_w.d_m;
        let r0_d_u32 = r0_d as u32;
        let r0_h_u32 = r0_w.n_heads as u32;
        let r0_dh = (r0_d / r0_w.n_heads) as u32;
        let r0_d_bytes = r0_d * 2;
        let char_rows = r0_b * TOTAL_CHARS_LEN as u32;
        let deck_rows = r0_b * MY_DECK_SLOTS as u32;

        // 1. 6-char R0HyperNet
        batch.pack_r0_chars_f16(
            arena.view(in_tok),
            w.dense_to_vocab.view(),
            w.id_emb_w.view(),
            w.gts_sem.view(),
            arena.view(sc.r0_in),
            r0_b,
            DENSE_VOCAB_SIZE as u32,
            vocab_clamped,
            tok_row_stride,
        )?;
        batch.gemm_f16(
            arena.view(sc.r0_in),
            r0_w.id_sem_proj_w.view(),
            None,
            None,
            arena.view(sc.r0_h_b),
            GemmConfig::new(char_rows, r0_d_u32, CHAR_EQUIP_IN_DIM as u32),
        )?;
        batch.rmsnorm_f16(
            arena.view(sc.r0_h_b),
            None,
            None,
            arena.view(sc.r0_norm),
            None,
            RmsNormConfig {
                apply_silu: true,
                ..RmsNormConfig::new(char_rows, r0_d_u32)
            },
        )?;
        batch.add_pos_emb_f16(
            arena.view(sc.r0_norm),
            r0_w.char_pos_emb_w.view(),
            arena.view(sc.r0_h_a),
            r0_b,
            TOTAL_CHARS_LEN as u32,
            r0_d_u32,
        )?;

        let mut cur_r0 = sc.r0_h_a;
        let mut nxt_r0 = sc.r0_h_b;
        for blk in &r0_w.blocks {
            batch.rmsnorm_f16(
                arena.view(cur_r0),
                None,
                None,
                arena.view(sc.r0_norm),
                None,
                RmsNormConfig::new(char_rows, r0_d_u32),
            )?;
            batch.gemm_f16(
                arena.view(sc.r0_norm),
                blk.qkv.view(),
                None,
                None,
                arena.view(sc.r0_qkv),
                GemmConfig::new(char_rows, 3 * r0_d_u32, r0_d_u32),
            )?;
            batch.gemm_f16(
                arena.view(sc.r0_norm),
                blk.self_gate.view(),
                None,
                None,
                arena.view(sc.r0_gate),
                GemmConfig::new(char_rows, r0_h_u32, r0_d_u32),
            )?;
            batch.sdpa_qknorm_f16(
                arena.subview(sc.r0_qkv, 0),
                arena.subview(sc.r0_qkv, r0_d_bytes),
                arena.subview(sc.r0_qkv, 2 * r0_d_bytes),
                None,
                Some(arena.view(sc.r0_gate)),
                arena.view(sc.r0_attn),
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
                arena.view(sc.r0_attn),
                blk.o_proj.view(),
                None,
                Some(arena.view(cur_r0)),
                arena.view(nxt_r0),
                GemmConfig {
                    m: char_rows,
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
                arena.view(sc.r0_norm),
                None,
                RmsNormConfig::new(char_rows, r0_d_u32),
            )?;
            match &blk.ffn {
                FfnWeights::ReLuSq { fc1, fc2, d_ff } => {
                    batch.gemm_f16(
                        arena.view(sc.r0_norm),
                        fc1.view(),
                        None,
                        None,
                        arena.view(sc.r0_ff1),
                        GemmConfig {
                            m: char_rows,
                            n: *d_ff as u32,
                            k: r0_d_u32,
                            has_bias: false,
                            has_residual: false,
                            apply_relu_sq: true,
                        },
                    )?;
                    batch.gemm_f16(
                        arena.view(sc.r0_ff1),
                        fc2.view(),
                        None,
                        Some(arena.view(cur_r0)),
                        arena.view(nxt_r0),
                        GemmConfig {
                            m: char_rows,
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
                        arena.view(sc.r0_norm),
                        gate_up.view(),
                        None,
                        None,
                        arena.view(sc.r0_ff1),
                        GemmConfig::new(char_rows, (*d_ff * 2) as u32, r0_d_u32),
                    )?;
                    batch.swiglu_f16(
                        arena.view(sc.r0_ff1),
                        arena.view(sc.r0_ff2),
                        char_rows,
                        *d_ff as u32,
                    )?;
                    batch.gemm_f16(
                        arena.view(sc.r0_ff2),
                        down.view(),
                        None,
                        Some(arena.view(cur_r0)),
                        arena.view(nxt_r0),
                        GemmConfig {
                            m: char_rows,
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
            arena.view(sc.r0_norm),
            None,
            RmsNormConfig::new(char_rows, r0_d_u32),
        )?;
        batch.gemm_f16(
            arena.view(sc.r0_norm),
            r0_w.out_char_proj_w.view(),
            None,
            None,
            zc_out_view,
            GemmConfig::new(char_rows, d_u32, r0_d_u32),
        )?;
        batch.r0_pool_mean_f16(
            arena.view(sc.r0_norm),
            arena.view(sc.r0_pooled),
            r0_b,
            r0_d_u32,
        )?;
        batch.gemm_f16(
            arena.view(sc.r0_pooled),
            r0_w.out_matchup_proj_w.view(),
            Some(r0_w.out_matchup_proj_b.view()),
            None,
            arena.view(sc.r0_zcm),
            GemmConfig {
                m: r0_b,
                n: d_u32,
                k: 2 * r0_d_u32,
                has_bias: true,
                has_residual: false,
                apply_relu_sq: false,
            },
        )?;

        // 2. Deck Bus + 4x30 Cross-Attention
        let bus_prod = w.bus_prod.as_ref().expect("bus_prod loaded");
        let bus_cons = w.bus_cons.as_ref().expect("bus_cons loaded");
        batch.pack_r0_deck_f16(
            arena.view(sc.in_deck),
            w.dense_to_vocab.view(),
            w.id_emb_w.view(),
            w.gts_sem.view(),
            arena.view(sc.deck_in),
            arena.view(sc.deck_present),
            arena.view(sc.deck_bias),
            arena.view(sc.has_deck),
            arena.view(sc.deck_vocab),
            r0_b,
            DENSE_VOCAB_SIZE as u32,
            vocab_clamped,
        )?;
        batch.gemm_f16(
            arena.view(sc.deck_in),
            r0_w.deck_in_proj_w.view(),
            None,
            None,
            arena.view(sc.d_lin),
            GemmConfig::new(deck_rows, r0_d_u32, CHAR_EQUIP_IN_DIM as u32),
        )?;
        batch.rmsnorm_f16(
            arena.view(sc.d_lin),
            None,
            None,
            arena.view(sc.d_b),
            None,
            RmsNormConfig {
                apply_silu: true,
                ..RmsNormConfig::new(deck_rows, r0_d_u32)
            },
        )?;
        batch.mul_row_mask_f16(
            arena.view(sc.d_b),
            None,
            arena.view(sc.deck_present),
            arena.view(sc.d_a),
            deck_rows,
            r0_d_u32,
        )?;
        batch.rmsnorm_f16(
            arena.view(sc.d_a),
            None,
            None,
            arena.view(sc.d_norm),
            None,
            RmsNormConfig::new(deck_rows, r0_d_u32),
        )?;
        batch.gemm_f16(
            arena.view(sc.d_norm),
            r0_w.deck_bus_in_w.view(),
            None,
            None,
            arena.view(sc.db_v),
            GemmConfig::new(deck_rows, R0_DECK_BUS_DIM as u32, r0_d_u32),
        )?;
        batch.gemm_f16(
            arena.view(sc.d_norm),
            r0_w.deck_bus_gate_w.view(),
            Some(r0_w.deck_bus_gate_b.view()),
            None,
            arena.view(sc.db_gate),
            GemmConfig {
                m: deck_rows,
                n: GTS_BUS_DIM as u32,
                k: r0_d_u32,
                has_bias: true,
                has_residual: false,
                apply_relu_sq: false,
            },
        )?;
        batch.r0_deck_bus_pass_f16(
            arena.view(sc.deck_vocab),
            arena.view(sc.deck_present),
            bus_prod.view(),
            bus_cons.view(),
            arena.view(sc.db_v),
            arena.view(sc.db_gate),
            arena.view(sc.db_read),
            r0_b,
            R0_DECK_BUS_DIM as u32,
            vocab_clamped,
        )?;
        batch.gemm_f16(
            arena.view(sc.db_read),
            r0_w.deck_bus_out_w.view(),
            None,
            None,
            arena.view(sc.d_b),
            GemmConfig::new(deck_rows, r0_d_u32, R0_DECK_BUS_DIM as u32),
        )?;
        batch.mul_row_mask_f16(
            arena.view(sc.d_b),
            Some(arena.view(sc.d_a)),
            arena.view(sc.deck_present),
            arena.view(sc.d_lin),
            deck_rows,
            r0_d_u32,
        )?;
        batch.rmsnorm_f16(
            arena.view(sc.d_lin),
            None,
            None,
            arena.view(sc.d_norm),
            None,
            RmsNormConfig::new(deck_rows, r0_d_u32),
        )?;
        batch.gemm_f16(
            arena.view(sc.d_norm),
            r0_w.deck_kv_proj_w.view(),
            None,
            None,
            arena.view(sc.d_kv),
            GemmConfig::new(deck_rows, 2 * r0_d_u32, r0_d_u32),
        )?;
        batch.sdpa_qknorm_f16(
            arena.view(sc.d_q_rep),
            arena.subview(sc.d_kv, 0),
            arena.subview(sc.d_kv, r0_d_bytes),
            Some(arena.view(sc.deck_bias)),
            Some(arena.view(sc.d_gate_rep)),
            arena.view(sc.d_attn),
            SdpaConfig {
                batch: r0_b,
                seq_q: R0_DECK_QUERIES as u32,
                seq_k: MY_DECK_SLOTS as u32,
                n_heads: r0_h_u32,
                d_head: r0_dh,
                q_row_stride: r0_d_u32,
                k_row_stride: 2 * r0_d_u32,
                v_row_stride: 2 * r0_d_u32,
                o_row_stride: r0_d_u32,
                scale: (r0_dh as f32).sqrt().recip(),
                eps: 1e-5,
                apply_qk_norm: true,
                mask_mode: SdpaMaskMode::Mask1D,
                apply_qwen_gate: true,
            },
        )?;
        batch.gemm_f16(
            arena.view(sc.d_attn),
            r0_w.deck_attn_o_w.view(),
            None,
            None,
            arena.view(sc.d_o),
            GemmConfig::new(r0_b * R0_DECK_QUERIES as u32, r0_d_u32, r0_d_u32),
        )?;
        batch.gemm_f16(
            arena.view(sc.d_o),
            r0_w.deck_out_proj_w.view(),
            None,
            None,
            arena.view(sc.r0_pooled),
            GemmConfig::new(r0_b, d_u32, R0_DECK_QUERIES as u32 * r0_d_u32),
        )?;
        batch.mul_row_mask_f16(
            arena.view(sc.r0_pooled),
            None,
            arena.view(sc.has_deck),
            zd_out_view,
            r0_b,
            d_u32,
        )?;
        batch.gemm_f16(
            zd_out_view,
            r0_w.deck_matchup_proj_w.view(),
            None,
            Some(arena.view(sc.r0_zcm)),
            zm_out_view,
            GemmConfig {
                m: r0_b,
                n: d_u32,
                k: d_u32,
                has_bias: false,
                has_residual: true,
                apply_relu_sq: false,
            },
        )?;
        batch.r0_speed_fuse_f16(
            zm_out_view,
            zd_out_view,
            r0_w.speed_proj_w.view(),
            r0_w.speed_proj_b.view(),
            zs_out_view,
            r0_b,
            d_u32,
        )?;
        Ok(())
    }

    fn populate_r0_cache_for_keys(
        &mut self,
        missing: &[(R0V9CacheKey, [i32; TOTAL_CHARS_LEN], [i32; MY_DECK_SLOTS])],
        pinned: &HashSet<R0V9CacheKey>,
    ) -> Result<(), MetalError> {
        if missing.is_empty() || self.weights.r0_compiler.is_none() {
            return Ok(());
        }
        let d = self.metadata.d_model;
        let d_u32 = d as u32;
        let vocab_clamped = self.weights.vocab_clamped as u32;
        let zc_row_bytes = TOTAL_CHARS_LEN * d * 2;
        let zm_row_bytes = d * 2;
        let zd_row_bytes = d * 2;
        let zs_row_bytes = R0_SPEED_DIM * 2;

        for chunk in missing.chunks(MAX_METAL_BATCH) {
            let r0_b = chunk.len();
            let mut packed_tok = Vec::with_capacity(r0_b * TOTAL_CHARS_LEN);
            let mut packed_deck = Vec::with_capacity(r0_b * MY_DECK_SLOTS);
            for (_, raw_c, raw_d) in chunk {
                packed_tok.extend_from_slice(raw_c);
                packed_deck.extend_from_slice(raw_d);
            }
            let sc = {
                let r0_w = self.weights.r0_compiler.as_ref().expect("checked");
                let arena = self.engine.arena_mut();
                arena.reset();
                let in_tok = arena.alloc_i32(r0_b * TOTAL_CHARS_LEN)?;
                arena.write_i32(in_tok, &packed_tok)?;
                let mut sc = Self::alloc_r0_scratch(arena, r0_w, r0_b, d, true)?;
                sc.in_tok_opt = Some(in_tok);
                arena.write_i32(sc.in_deck, &packed_deck)?;
                sc
            };

            let w = &self.weights;
            let r0_w = w.r0_compiler.as_ref().expect("checked");
            let in_tok = sc.in_tok_opt.expect("allocated");
            let r0_zc = sc.r0_zc_arena.expect("allocated");
            let r0_zm = sc.r0_zm_arena.expect("allocated");
            let r0_zd = sc.r0_zd_arena.expect("allocated");
            let r0_zs = sc.r0_zs_arena.expect("allocated");
            self.engine.encode_batch(|batch| {
                let arena = self.engine.arena();
                Self::encode_r0_deck_compiler(
                    batch,
                    arena,
                    w,
                    r0_w,
                    in_tok,
                    TOTAL_CHARS_LEN as u32,
                    sc,
                    d_u32,
                    vocab_clamped,
                    arena.view(r0_zc),
                    arena.view(r0_zm),
                    arena.view(r0_zd),
                    arena.view(r0_zs),
                )
            })?;

            let mut committed: Vec<(R0V9CacheKey, usize, bool)> = Vec::with_capacity(r0_b);
            {
                let abytes = self.engine.arena().buffer().as_bytes();
                let slab = self
                    .r0_slab
                    .as_mut()
                    .ok_or_else(|| MetalError::InvalidDimensions("r0_slab missing".into()))?;
                for (i, &(key, _, _)) in chunk.iter().enumerate() {
                    let (slot, is_new) = if let Some(&existing) = self.r0_cache.get(&key) {
                        (existing, false)
                    } else if let Some(s) = slab.alloc_or_evict_slot(
                        &mut self.r0_cache,
                        &mut self.r0_cache_order,
                        Some(pinned),
                    ) {
                        (s, true)
                    } else {
                        for &(_, prev_slot, was_new) in &committed {
                            if was_new {
                                slab.release_slot(prev_slot);
                            }
                        }
                        return Err(MetalError::InvalidDimensions(
                            "r0_slab exhausted with all entries pinned".into(),
                        ));
                    };
                    slab.write_entry(
                        slot,
                        &abytes[r0_zc.offset_bytes + i * zc_row_bytes
                            ..r0_zc.offset_bytes + (i + 1) * zc_row_bytes],
                        &abytes[r0_zm.offset_bytes + i * zm_row_bytes
                            ..r0_zm.offset_bytes + (i + 1) * zm_row_bytes],
                        &abytes[r0_zd.offset_bytes + i * zd_row_bytes
                            ..r0_zd.offset_bytes + (i + 1) * zd_row_bytes],
                        &abytes[r0_zs.offset_bytes + i * zs_row_bytes
                            ..r0_zs.offset_bytes + (i + 1) * zs_row_bytes],
                    );
                    committed.push((key, slot, is_new));
                }
            }
            for (key, slot, _) in committed {
                self.commit_r0_slot(key, slot);
            }
        }
        Ok(())
    }

    pub fn forward_search(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.forward_chunked(
            ForwardMode::Search,
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            None,
            action_mask,
            bsz,
        )
    }

    pub fn forward_search_with_belief(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.forward_chunked(
            ForwardMode::SearchWithBelief,
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            None,
            action_mask,
            bsz,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_search_with_oracle(
        &mut self,
        actor_obs: &[f32],
        token_ids: &[i32],
        char_equip_ids: &[i32],
        my_deck_ids: Option<&[i32]>,
        critic_priv: &[f32],
        action_mask: &[f32],
        bsz: usize,
    ) -> Result<MetalForwardResult, MetalError> {
        self.forward_chunked(
            ForwardMode::SearchWithOracle,
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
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
        my_deck_ids: Option<&[i32]>,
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
                "v9 input slice lengths mismatch for bsz={bsz}: obs={} tok={} eq={} mask={}",
                actor_obs.len(),
                token_ids.len(),
                char_equip_ids.len(),
                action_mask.len()
            )));
        }
        if let Some(md) = my_deck_ids
            && md.len() != bsz * MY_DECK_SLOTS
        {
            return Err(MetalError::InvalidDimensions(format!(
                "my_deck_ids len {} != bsz * {} ({})",
                md.len(),
                MY_DECK_SLOTS,
                bsz * MY_DECK_SLOTS
            )));
        }
        let priv_dim = self.metadata.privileged_dim();
        if let Some(pv) = critic_priv
            && pv.len() != bsz * priv_dim
        {
            return Err(MetalError::InvalidDimensions(format!(
                "critic_priv len {} != bsz * {} ({})",
                pv.len(),
                priv_dim,
                bsz * priv_dim
            )));
        }

        if bsz <= MAX_METAL_BATCH {
            return self.forward_single_cmdbuf(
                mode,
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                critic_priv,
                action_mask,
                bsz,
            );
        }

        let mut all_lp = Vec::with_capacity(bsz * ACTION_SPACE_SIZE);
        let mut all_pwin = Vec::with_capacity(bsz);
        let mut all_belief =
            (mode == ForwardMode::SearchWithBelief).then(|| Vec::with_capacity(bsz * priv_dim));
        let mut all_owin = (mode == ForwardMode::SearchWithOracle).then(|| Vec::with_capacity(bsz));
        let mut total_timing = BatchTiming::default();

        let mut start = 0usize;
        while start < bsz {
            let end = (start + MAX_METAL_BATCH).min(bsz);
            let sub = end - start;
            let md_sub = my_deck_ids.map(|md| &md[start * MY_DECK_SLOTS..end * MY_DECK_SLOTS]);
            let pv_sub = critic_priv.map(|pv| &pv[start * priv_dim..end * priv_dim]);
            let res = self.forward_single_cmdbuf(
                mode,
                &actor_obs[start * ACTOR_OBS_DIM..end * ACTOR_OBS_DIM],
                &token_ids[start * NUM_ENTITY_TOKENS..end * NUM_ENTITY_TOKENS],
                &char_equip_ids[start * CHAR_EQUIP_SLOTS..end * CHAR_EQUIP_SLOTS],
                md_sub,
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
        my_deck_ids: Option<&[i32]>,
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
        let vocab_clamped = self.weights.vocab_clamped as u32;
        let zero_deck_row = [0i32; MY_DECK_SLOTS];

        enum R0ExecPlan {
            Disabled,
            CacheHit(usize),
            GatheredCache(Vec<usize>),
            CacheMiss { key: R0V9CacheKey, slot: usize },
            BatchArena,
        }

        let r0_plan = if self.weights.r0_compiler.is_some() {
            if self.r0_cache_enabled {
                if let Some(key) = self.extract_homogeneous_key(token_ids, my_deck_ids, bsz) {
                    if let Some(&slot) = self.r0_cache.get(&key) {
                        R0ExecPlan::CacheHit(slot)
                    } else if let Some(slab) = self.r0_slab.as_mut()
                        && let Some(slot) = slab.alloc_or_evict_slot(
                            &mut self.r0_cache,
                            &mut self.r0_cache_order,
                            None,
                        )
                    {
                        R0ExecPlan::CacheMiss { key, slot }
                    } else {
                        R0ExecPlan::BatchArena
                    }
                } else {
                    let mut row_keys = Vec::with_capacity(bsz);
                    let mut missing = Vec::new();
                    let mut seen_missing = HashSet::new();
                    for row in 0..bsz {
                        let key = self.cache_key_for_row(token_ids, my_deck_ids, row);
                        if !self.r0_cache.contains_key(&key) && seen_missing.insert(key) {
                            let bt = row * NUM_ENTITY_TOKENS;
                            let mut raw_c = [0i32; TOTAL_CHARS_LEN];
                            raw_c.copy_from_slice(&token_ids[bt..bt + TOTAL_CHARS_LEN]);
                            let mut raw_d = [0i32; MY_DECK_SLOTS];
                            if let Some(md) = my_deck_ids {
                                let bd = row * MY_DECK_SLOTS;
                                raw_d.copy_from_slice(&md[bd..bd + MY_DECK_SLOTS]);
                            }
                            missing.push((key, raw_c, raw_d));
                        }
                        row_keys.push(key);
                    }
                    if !missing.is_empty() {
                        let pinned: HashSet<R0V9CacheKey> = row_keys.iter().copied().collect();
                        self.populate_r0_cache_for_keys(&missing, &pinned)?;
                    }
                    let row_slots: Vec<usize> = row_keys
                        .iter()
                        .map(|k| *self.r0_cache.get(k).expect("ensured cached"))
                        .collect();
                    R0ExecPlan::GatheredCache(row_slots)
                }
            } else {
                R0ExecPlan::BatchArena
            }
        } else {
            R0ExecPlan::Disabled
        };

        let mut exec = || -> Result<MetalForwardResult, MetalError> {
            let d_bus = self.weights.full_bus96.as_ref().map_or(0, |b| b.d_bus);
            let has_adt = self.weights.adt.is_some();
            let attnres_meta = self
                .weights
                .block_attnres
                .as_ref()
                .map(|a| (a.group_size, a.max_slots));

            let priv_dim = self.metadata.privileged_dim();
            let (
                in_obs,
                in_tok,
                in_eq,
                in_mask,
                in_priv,
                g_feat,
                t_in,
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
                r0_gathered,
                r0_scratch,
                simple_deck_scratch,
                bus_scratch,
                ffn_mods_slice,
                attnres_bank,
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
                    Some(arena.alloc_f32(bsz * priv_dim)?)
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
                let eq_in_v7 = arena.alloc_f16(bsz * CHAR_EQUIP_SLOTS * CHAR_EQUIP_IN_DIM)?;
                let eq_present_v7 = arena.alloc_f16(bsz * CHAR_EQUIP_SLOTS)?;
                let simple_deck_scratch = if self.weights.deck_simple_fc_w.is_some()
                    && let Some(md) = my_deck_ids
                {
                    let in_d = arena.alloc_i32(bsz * MY_DECK_SLOTS)?;
                    arena.write_i32(in_d, md)?;
                    let d_mean = arena.alloc_f16(bsz * CHAR_EQUIP_IN_DIM)?;
                    let z_d = arena.alloc_f16(bsz * d)?;
                    Some((in_d, d_mean, z_d))
                } else {
                    None
                };
                let h_chars = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;
                let sheaf_r_h = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;
                let sheaf_ev = arena.alloc_f16(bsz * CHAR_EQUIP_SLOTS * 2 * d)?;

                let core_live = arena.alloc_f16(bsz * REGISTER_TOK_IDX)?;
                let ctx_bias = arena.alloc_f16(bsz * CONTEXT_TOKENS)?;
                let hand_bank_oh = arena.alloc_f16(bsz * MY_HANDS_LEN * 5)?;

                let g_lin = arena.alloc_f16(bsz * d)?;
                let g_proj = arena.alloc_f16(bsz * d)?;
                let tok_lin = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * d)?;
                let e_tok_raw = arena.alloc_f16(bsz * NUM_ENTITY_TOKENS * d)?;
                let char_eq_proj = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;

                let r0_gathered = if let R0ExecPlan::GatheredCache(ref row_slots) = r0_plan {
                    let zc_rb = TOTAL_CHARS_LEN * d * 2;
                    let zm_rb = d * 2;
                    let zd_rb = d * 2;
                    let zs_rb = R0_SPEED_DIM * 2;
                    let g_zc = arena.alloc_f16(bsz * TOTAL_CHARS_LEN * d)?;
                    let g_zm = arena.alloc_f16(bsz * d)?;
                    let g_zd = arena.alloc_f16(bsz * d)?;
                    let g_zs = arena.alloc_f16(bsz * R0_SPEED_DIM)?;
                    let slab = self.r0_slab.as_ref().expect("r0_slab allocated");
                    let l = slab.layout;
                    let sbytes = slab.buffer.as_bytes();
                    let abytes = arena.buffer_mut().as_bytes_mut();
                    for (row, &slot) in row_slots.iter().enumerate() {
                        let (s, e) = l.field_range(slot, l.zc_off, l.zc_bytes);
                        abytes[g_zc.offset_bytes + row * zc_rb
                            ..g_zc.offset_bytes + (row + 1) * zc_rb]
                            .copy_from_slice(&sbytes[s..e]);
                        let (s, e) = l.field_range(slot, l.zm_off, l.zm_bytes);
                        abytes[g_zm.offset_bytes + row * zm_rb
                            ..g_zm.offset_bytes + (row + 1) * zm_rb]
                            .copy_from_slice(&sbytes[s..e]);
                        let (s, e) = l.field_range(slot, l.zd_off, l.zd_bytes);
                        abytes[g_zd.offset_bytes + row * zd_rb
                            ..g_zd.offset_bytes + (row + 1) * zd_rb]
                            .copy_from_slice(&sbytes[s..e]);
                        let (s, e) = l.field_range(slot, l.zs_off, l.zs_bytes);
                        abytes[g_zs.offset_bytes + row * zs_rb
                            ..g_zs.offset_bytes + (row + 1) * zs_rb]
                            .copy_from_slice(&sbytes[s..e]);
                    }
                    Some((g_zc, g_zm, g_zd, g_zs))
                } else {
                    None
                };

                let r0_scratch = if let Some(ref r0_w) = self.weights.r0_compiler {
                    match &r0_plan {
                        R0ExecPlan::CacheMiss { .. } => {
                            let sc = Self::alloc_r0_scratch(arena, r0_w, 1, d, false)?;
                            let row0 =
                                my_deck_ids.map_or(&zero_deck_row[..], |md| &md[..MY_DECK_SLOTS]);
                            arena.write_i32(sc.in_deck, row0)?;
                            Some(sc)
                        }
                        R0ExecPlan::BatchArena => {
                            let sc = Self::alloc_r0_scratch(arena, r0_w, bsz, d, true)?;
                            if let Some(md) = my_deck_ids {
                                arena.write_i32(sc.in_deck, md)?;
                            } else {
                                let zeros = vec![0i32; bsz * MY_DECK_SLOTS];
                                arena.write_i32(sc.in_deck, &zeros)?;
                            }
                            Some(sc)
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                let bus_scratch = if d_bus > 0 {
                    let v_core = arena.alloc_f16(bsz * CORE_TOKENS * d_bus)?;
                    let v_ctx = arena.alloc_f16(bsz * CONTEXT_TOKENS * d_bus)?;
                    let gate_l = arena.alloc_f16(bsz * CORE_TOKENS * GTS_BUS_DIM)?;
                    let read = arena.alloc_f16(bsz * CORE_TOKENS * d_bus)?;
                    Some((v_core, v_ctx, gate_l, read))
                } else {
                    None
                };

                let ffn_mods_slice = has_adt
                    .then(|| arena.alloc_f16(n_layers * bsz * d))
                    .transpose()?;
                let attnres_bank = attnres_meta
                    .map(|(_, max_slots)| arena.alloc_f16(max_slots * bsz * CORE_TOKENS * d))
                    .transpose()?;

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
                let critic_in = arena.alloc_f16(bsz * (d + priv_dim))?;

                let q_card = arena.alloc_f16(bsz * MY_HANDS_LEN * PTR_DIM)?;
                let k_banks = arena.alloc_f16(bsz * 20 * PTR_DIM)?;
                let sel_q = arena.alloc_f16(bsz * PTR_DIM)?;
                let sel_k = arena.alloc_f16(bsz * 5 * PTR_DIM)?;
                let play_5bank = arena.alloc_f16(bsz * MY_HANDS_LEN * 5)?;

                let out_lp = arena.alloc_f32(bsz * ACTION_SPACE_SIZE)?;
                let out_pwin = arena.alloc_f32(bsz)?;
                let out_belief = (mode == ForwardMode::SearchWithBelief)
                    .then(|| arena.alloc_f32(bsz * priv_dim))
                    .transpose()?;
                let out_owin = (mode == ForwardMode::SearchWithOracle)
                    .then(|| arena.alloc_f32(bsz))
                    .transpose()?;

                (
                    in_obs,
                    in_tok,
                    in_eq,
                    in_mask,
                    in_priv,
                    g_feat,
                    t_in,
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
                    r0_gathered,
                    r0_scratch,
                    simple_deck_scratch,
                    bus_scratch,
                    ffn_mods_slice,
                    attnres_bank,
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

            let arena = self.engine.arena();
            let w = &self.weights;
            let ptr_scale = (PTR_DIM as f32).sqrt().recip();
            let d_bytes = d * 2;
            let core_rows = b * CORE_TOKENS as u32;
            let slot_stride_bytes = bsz * CORE_TOKENS * d * 2;

            let timing = self.engine.encode_batch_timed(|batch| {
                // Stage 1: Input packing using baked `gts_sem`
                batch.pack_tokens_f16(
                    arena.view(in_obs),
                    arena.view(in_tok),
                    w.dense_to_vocab.view(),
                    w.id_emb_w.view(),
                    w.gts_sem.view(),
                    arena.view(t_in),
                    arena.view(core_live),
                    arena.view(ctx_bias),
                    arena.view(hand_bank_oh),
                    b,
                    DENSE_VOCAB_SIZE as u32,
                    vocab_clamped,
                    TOKEN_IN_PADDED_DIM as u32,
                )?;
                match &w.sheaf_equip {
                    EquipWeightsV9::Sheaf(_) => {
                        batch.pack_global_and_equip_v7_f16(
                            arena.view(in_obs),
                            arena.view(in_eq),
                            w.dense_to_vocab.view(),
                            w.id_emb_w.view(),
                            w.equip_slot_emb_w.view(),
                            w.gts_sem.view(),
                            arena.view(g_feat),
                            arena.view(eq_in_v7),
                            arena.view(eq_present_v7),
                            b,
                            DENSE_VOCAB_SIZE as u32,
                            vocab_clamped,
                        )?;
                    }
                    EquipWeightsV9::MeanLinear(_) => {
                        batch.pack_global_and_equip_mean_f16(
                            arena.view(in_obs),
                            arena.view(in_eq),
                            w.dense_to_vocab.view(),
                            w.id_emb_w.view(),
                            w.equip_slot_emb_w.view(),
                            w.gts_sem.view(),
                            arena.view(g_feat),
                            arena.view(eq_in_v7),
                            b,
                            DENSE_VOCAB_SIZE as u32,
                            vocab_clamped,
                        )?;
                    }
                }

                // Stage 2: Global + Token projections + equipment fusion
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

                match &w.sheaf_equip {
                    EquipWeightsV9::Sheaf(sheaf) => {
                        batch.gather_chars_f16(
                            arena.view(e_tok_raw),
                            arena.view(h_chars),
                            b,
                            d_u32,
                        )?;
                        batch.gemm_f16(
                            arena.view(h_chars),
                            sheaf.w_r_h.view(),
                            None,
                            None,
                            arena.view(sheaf_r_h),
                            GemmConfig::new(b * TOTAL_CHARS_LEN as u32, d_u32, d_u32),
                        )?;
                        batch.gemm_f16(
                            arena.view(eq_in_v7),
                            sheaf.w_ev.view(),
                            None,
                            None,
                            arena.view(sheaf_ev),
                            GemmConfig::new(
                                b * CHAR_EQUIP_SLOTS as u32,
                                2 * d_u32,
                                CHAR_EQUIP_IN_DIM as u32,
                            ),
                        )?;
                        batch.sheaf_equip_reduce_f16(
                            arena.view(sheaf_r_h),
                            arena.view(sheaf_ev),
                            arena.view(eq_present_v7),
                            arena.view(char_eq_proj),
                            b,
                            d_u32,
                        )?;
                    }
                    EquipWeightsV9::MeanLinear(fc_w) => {
                        batch.gemm_f16(
                            arena.view(eq_in_v7),
                            fc_w.view(),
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

                let simple_z_deck = if let (Some(dfc_w), Some((in_d, d_mean, z_d))) =
                    (&w.deck_simple_fc_w, simple_deck_scratch)
                {
                    batch.pack_simple_deck_mean_f16(
                        arena.view(in_d),
                        w.dense_to_vocab.view(),
                        w.id_emb_w.view(),
                        w.gts_sem.view(),
                        arena.view(d_mean),
                        b,
                        DENSE_VOCAB_SIZE as u32,
                        vocab_clamped,
                    )?;
                    batch.gemm_f16(
                        arena.view(d_mean),
                        dfc_w.view(),
                        None,
                        None,
                        arena.view(z_d),
                        GemmConfig::new(b, d_u32, CHAR_EQUIP_IN_DIM as u32),
                    )?;
                    Some(arena.view(z_d))
                } else {
                    None
                };

                // Stage 3: R0-DeckCompiler (0 dispatches on cache hit / gathered cache!)
                let (r0_zc_v, r0_zm_v, r0_zd_v, r0_zs_v, r0_bcast) =
                    match (&w.r0_compiler, &r0_plan) {
                        (Some(_), R0ExecPlan::CacheHit(slot)) => {
                            let (zc, zm, zd, zs) = self
                                .r0_slab
                                .as_ref()
                                .expect("r0_slab allocated")
                                .views(*slot)?;
                            (Some(zc), Some(zm), Some(zd), Some(zs), true)
                        }
                        (Some(_), R0ExecPlan::GatheredCache(_)) => {
                            let (zc, zm, zd, zs) = r0_gathered.expect("allocated");
                            (
                                Some(arena.view(zc)),
                                Some(arena.view(zm)),
                                Some(arena.view(zd)),
                                Some(arena.view(zs)),
                                false,
                            )
                        }
                        (Some(r0_w), R0ExecPlan::CacheMiss { slot, .. }) => {
                            let sc = r0_scratch.expect("allocated");
                            let (zc, zm, zd, zs) = self
                                .r0_slab
                                .as_ref()
                                .expect("r0_slab allocated")
                                .views(*slot)?;
                            Self::encode_r0_deck_compiler(
                                batch,
                                arena,
                                w,
                                r0_w,
                                in_tok,
                                NUM_ENTITY_TOKENS as u32,
                                sc,
                                d_u32,
                                vocab_clamped,
                                zc,
                                zm,
                                zd,
                                zs,
                            )?;
                            (Some(zc), Some(zm), Some(zd), Some(zs), true)
                        }
                        (Some(r0_w), R0ExecPlan::BatchArena) => {
                            let sc = r0_scratch.expect("allocated");
                            let zc = sc.r0_zc_arena.expect("allocated");
                            let zm = sc.r0_zm_arena.expect("allocated");
                            let zd = sc.r0_zd_arena.expect("allocated");
                            let zs = sc.r0_zs_arena.expect("allocated");
                            Self::encode_r0_deck_compiler(
                                batch,
                                arena,
                                w,
                                r0_w,
                                in_tok,
                                NUM_ENTITY_TOKENS as u32,
                                sc,
                                d_u32,
                                vocab_clamped,
                                arena.view(zc),
                                arena.view(zm),
                                arena.view(zd),
                                arena.view(zs),
                            )?;
                            (
                                Some(arena.view(zc)),
                                Some(arena.view(zm)),
                                Some(arena.view(zd)),
                                Some(arena.view(zs)),
                                false,
                            )
                        }
                        _ => (None, None, simple_z_deck, None, false),
                    };

                // Stage 4: Split Core 32 + Ctx 64 + R0 injection (0..6, 30, 31)
                let split_core_dst = match (attnres_bank, w.full_bus96.is_some()) {
                    (Some(bank), false) => arena.subview(bank, 0),
                    _ => arena.view(core_a),
                };
                batch.split_fuse_core_ctx_v9_f16(
                    arena.view(e_tok_raw),
                    arena.view(char_eq_proj),
                    arena.view(g_proj),
                    w.core_pos_emb_w.view(),
                    w.ctx_pos_emb_w.view(),
                    r0_zc_v,
                    r0_zm_v,
                    r0_zd_v,
                    split_core_dst,
                    arena.view(ctx_tok),
                    arena.view(ptr_ctx_raw),
                    b,
                    d_u32,
                    r0_bcast,
                )?;

                // Shared Context 64 RMSNorm (reused by both FullBus96Pass and cross_kv!)
                batch.rmsnorm_f16(
                    arena.view(ctx_tok),
                    None,
                    None,
                    arena.view(ctx_norm),
                    None,
                    RmsNormConfig::new(b * CONTEXT_TOKENS as u32, d_u32),
                )?;

                // Stage 5: FullBus96 (`96 -> 32-ch -> Core 32`)
                let core_init_view = if let Some(ref bus) = w.full_bus96 {
                    let (v_core, v_ctx, gate_l, read) = bus_scratch.expect("allocated");
                    let d_bus_u32 = bus.d_bus as u32;
                    let bus_prod = w.bus_prod.as_ref().expect("loaded");
                    let bus_cons = w.bus_cons.as_ref().expect("loaded");
                    let bus_dst = attnres_bank
                        .map_or_else(|| arena.view(core_b), |bank| arena.subview(bank, 0));
                    batch.rmsnorm_f16(
                        arena.view(core_a),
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
                        arena.view(v_core),
                        GemmConfig::new(core_rows, d_bus_u32, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(ctx_norm),
                        bus.bus_in_w.view(),
                        None,
                        None,
                        arena.view(v_ctx),
                        GemmConfig::new(b * CONTEXT_TOKENS as u32, d_bus_u32, d_u32),
                    )?;
                    batch.gemm_f16(
                        arena.view(h_norm),
                        bus.bus_gate_w.view(),
                        Some(bus.bus_gate_b.view()),
                        None,
                        arena.view(gate_l),
                        GemmConfig {
                            m: core_rows,
                            n: GTS_BUS_DIM as u32,
                            k: d_u32,
                            has_bias: true,
                            has_residual: false,
                            apply_relu_sq: false,
                        },
                    )?;
                    batch.full_bus96_incidence_pass_f16(
                        arena.view(in_obs),
                        arena.view(in_tok),
                        w.dense_to_vocab.view(),
                        bus_prod.view(),
                        bus_cons.view(),
                        arena.view(v_core),
                        arena.view(v_ctx),
                        bus.prio_96.view(),
                        arena.view(gate_l),
                        arena.view(read),
                        b,
                        d_bus_u32,
                        DENSE_VOCAB_SIZE as u32,
                        vocab_clamped,
                    )?;
                    batch.gemm_f16(
                        arena.view(read),
                        bus.bus_out_w.view(),
                        None,
                        Some(arena.view(core_a)),
                        bus_dst,
                        GemmConfig {
                            m: core_rows,
                            n: d_u32,
                            k: d_bus_u32,
                            has_bias: false,
                            has_residual: true,
                            apply_relu_sq: false,
                        },
                    )?;
                    bus_dst
                } else {
                    split_core_dst
                };

                // Stage 6: ADT([GLOBAL_CLS, z_speed]) -> per-layer FFN modulations
                if let (Some(adt_w), Some(mods_sl)) = (&w.adt, ffn_mods_slice) {
                    batch.adt_compute_mods_v9_f16(
                        core_init_view,
                        r0_zs_v,
                        adt_w.router_w.view(),
                        adt_w.router_b.view(),
                        adt_w.mod_fused_w.view(),
                        arena.view(mods_sl),
                        b,
                        d_u32,
                        adt_w.n_modes as u32,
                        n_layers as u32,
                        r0_bcast,
                    )?;
                }

                // Shared Context 64 K/V projection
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

                // Stage 7: L HybridBlocks (`layer_schedule_v9` + optional Kimi Block-Delta AttnRes)
                let final_core_view =
                    if let (Some(bank), Some(ar_w)) = (attnres_bank, &w.block_attnres) {
                        let mut completed_count = 1usize;
                        let mut has_cur = false;
                        for (layer_idx, blk) in w.blocks.iter().enumerate() {
                            let h_in_view = if layer_idx == 0 {
                                arena.subview(bank, 0)
                            } else {
                                if layer_idx % ar_w.group_size == 0 && has_cur {
                                    completed_count += 1;
                                    has_cur = false;
                                }
                                let num_sources = completed_count + usize::from(has_cur);
                                batch.block_attnres_aggregate_f16(
                                    arena.view(bank),
                                    ar_w.depth_queries.view(),
                                    arena.view(core_a),
                                    core_rows,
                                    d_u32,
                                    num_sources as u32,
                                    (layer_idx - 1) as u32,
                                )?;
                                arena.view(core_a)
                            };

                            let mut cur_v = h_in_view;
                            let mut use_b = true;
                            if let Some(ref ca) = blk.cross {
                                let dst_slice = if use_b { core_b } else { core_a };
                                use_b = !use_b;
                                batch.rmsnorm_f16(
                                    cur_v,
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
                                    Some(cur_v),
                                    arena.view(dst_slice),
                                    GemmConfig {
                                        m: core_rows,
                                        n: d_u32,
                                        k: d_u32,
                                        has_bias: false,
                                        has_residual: true,
                                        apply_relu_sq: false,
                                    },
                                )?;
                                cur_v = arena.view(dst_slice);
                            }
                            if let Some(ref sa) = blk.self_attn {
                                let dst_slice = if use_b { core_b } else { core_a };
                                batch.rmsnorm_f16(
                                    cur_v,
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
                                    Some(cur_v),
                                    arena.view(dst_slice),
                                    GemmConfig {
                                        m: core_rows,
                                        n: d_u32,
                                        k: d_u32,
                                        has_bias: false,
                                        has_residual: true,
                                        apply_relu_sq: false,
                                    },
                                )?;
                                cur_v = arena.view(dst_slice);
                            }

                            let ffn_dst = arena.subview(bank, completed_count * slot_stride_bytes);
                            Self::encode_block_ffn(
                                batch,
                                arena,
                                &blk.ffn,
                                cur_v,
                                ffn_dst,
                                h_norm,
                                ff_buf1,
                                ff_buf2,
                                attn_out,
                                ffn_mods_slice,
                                b,
                                core_rows,
                                d_u32,
                                layer_idx as u32,
                            )?;
                            has_cur = true;
                        }
                        let final_sources = completed_count + usize::from(has_cur);
                        batch.block_attnres_aggregate_f16(
                            arena.view(bank),
                            ar_w.out_query.view(),
                            arena.view(core_a),
                            core_rows,
                            d_u32,
                            final_sources as u32,
                            0,
                        )?;
                        arena.view(core_a)
                    } else {
                        let (mut cur_core, mut nxt_core) = if w.full_bus96.is_some() {
                            (core_b, core_a)
                        } else {
                            (core_a, core_b)
                        };
                        for (layer_idx, blk) in w.blocks.iter().enumerate() {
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
                            Self::encode_block_ffn(
                                batch,
                                arena,
                                &blk.ffn,
                                arena.view(cur_core),
                                arena.view(nxt_core),
                                h_norm,
                                ff_buf1,
                                ff_buf2,
                                attn_out,
                                ffn_mods_slice,
                                b,
                                core_rows,
                                d_u32,
                                layer_idx as u32,
                            )?;
                            std::mem::swap(&mut cur_core, &mut nxt_core);
                        }
                        arena.view(cur_core)
                    };

                // Stage 8: Reused-KV [9]x32 pointer cross-attention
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

                // Stage 9: Context pooling + optional actor_h3
                batch.pool_ctx_cat_f16(
                    final_core_view,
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

                // Stage 10: Policy + p_win + optional belief + optional oracle
                batch.policy_ptr_proj32_f16(
                    final_core_view,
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
                    final_core_view,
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
                        priv_dim as u32,
                        d_u32,
                        false,
                    )?;
                }

                if let (Some(priv_sl), Some(owin_out), Some(oracle_w)) =
                    (in_priv, out_owin, w.oracle.as_ref())
                {
                    batch.concat_ctx_priv_f16(
                        arena.view(ctx_raw_slice),
                        arena.view(priv_sl),
                        arena.view(critic_in),
                        b,
                        d_u32,
                        priv_dim as u32,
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
                            k: (d + priv_dim) as u32,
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

            let (log_probs, p_win, belief, oracle_win) = {
                let arena = self.engine.arena();
                let log_probs = arena.read_f32(out_lp, bsz * ACTION_SPACE_SIZE)?;
                let p_win = arena.read_f32(out_pwin, bsz)?;
                let belief = out_belief
                    .map(|sl| arena.read_f32(sl, bsz * priv_dim))
                    .transpose()?;
                let oracle_win = out_owin.map(|sl| arena.read_f32(sl, bsz)).transpose()?;
                (log_probs, p_win, belief, oracle_win)
            };

            Ok(MetalForwardResult {
                log_probs,
                p_win,
                belief,
                oracle_win,
                timing,
            })
        };
        let exec_res = exec();
        match (exec_res, r0_plan) {
            (Ok(out), R0ExecPlan::CacheMiss { key, slot }) => {
                self.commit_r0_slot(key, slot);
                Ok(out)
            }
            (Err(e), R0ExecPlan::CacheMiss { slot, .. }) => {
                if let Some(slab) = self.r0_slab.as_mut() {
                    slab.release_slot(slot);
                }
                Err(e)
            }
            (res, _) => res,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_block_ffn(
        batch: &mut ComputeBatch<'_>,
        arena: &SharedArena,
        ffn: &FfnWeights,
        cur_v: BufferView<'_>,
        dst_v: BufferView<'_>,
        h_norm: ArenaSlice,
        ff_buf1: ArenaSlice,
        ff_buf2: ArenaSlice,
        attn_out: ArenaSlice,
        ffn_mods_slice: Option<ArenaSlice>,
        b: u32,
        core_rows: u32,
        d_u32: u32,
        layer_idx: u32,
    ) -> Result<(), MetalError> {
        batch.rmsnorm_f16(
            cur_v,
            None,
            None,
            arena.view(h_norm),
            None,
            RmsNormConfig::new(core_rows, d_u32),
        )?;
        match (ffn, ffn_mods_slice) {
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
                    cur_v,
                    arena.view(attn_out),
                    arena.view(mods_sl),
                    dst_v,
                    b,
                    CORE_TOKENS as u32,
                    d_u32,
                    layer_idx,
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
                    Some(cur_v),
                    dst_v,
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
                    cur_v,
                    arena.view(attn_out),
                    arena.view(mods_sl),
                    dst_v,
                    b,
                    CORE_TOKENS as u32,
                    d_u32,
                    layer_idx,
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
                    Some(cur_v),
                    dst_v,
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
        Ok(())
    }
}

/// Exact 13-prefix allowlist for tensors legitimately unused by native Metal `MetalRetaimV9`
/// (7 train-only prefixes + 6 Metal-unused Burn heads emitted in all v9 checkpoints).
pub(crate) fn is_v9_metal_allowed_unused_key(key: &str) -> bool {
    const ALLOWED_PREFIXES: [&str; 13] = [
        // Train-only prefixes (7)
        "gts_encoder.",
        "critic_opp_hand_",
        "critic_win_iaac.",
        "nrs_head.",
        "r0_speed_head.",
        "r0_first_ko_head.",
        "r0_duel_oracle_head.",
        // Metal-unused Burn heads (6)
        "belief_static_fc1.",
        "belief_static_fc2.",
        "critic_hl.",
        "aux_eor_hp.",
        "aux_eor_ko.",
        "aux_char_surv.",
    ];
    ALLOWED_PREFIXES.iter().any(|p| key.starts_with(p))
}

#[cfg(test)]
mod metal_v9_meta_tests {
    use super::{R0V9SlabLayout, is_v9_metal_allowed_unused_key};

    #[test]
    fn r0_v9_slab_layout_is_256b_aligned_and_disjoint() {
        let l = R0V9SlabLayout::new(2048, 384);
        assert_eq!(l.zc_off % 256, 0);
        assert_eq!(l.zm_off % 256, 0);
        assert_eq!(l.zd_off % 256, 0);
        assert_eq!(l.zs_off % 256, 0);
        assert_eq!(l.slot_stride % 256, 0);
        assert!(l.zc_off + l.zc_bytes <= l.zm_off);
        assert!(l.zm_off + l.zm_bytes <= l.zd_off);
        assert!(l.zd_off + l.zd_bytes <= l.zs_off);
        assert!(l.zs_off + l.zs_bytes <= l.slot_stride);
        // ~12.5 MiB total at D=384, vs ~128 MiB across 8,192 separate page-aligned MTLBuffers.
        assert_eq!(l.slot_stride, 6400);
        assert_eq!(l.total_bytes(), 2048 * 6400);
        assert!(l.total_bytes() < 14 * 1024 * 1024);
    }

    #[test]
    fn metal_v9_allowed_unused_prefix_contract() {
        for ok in [
            "gts_encoder.layer0.weight",
            "critic_opp_hand_fc.weight",
            "critic_win_iaac.weight",
            "nrs_head.weight",
            "r0_speed_head.weight",
            "r0_first_ko_head.weight",
            "r0_duel_oracle_head.weight",
            "belief_static_fc1.weight",
            "belief_static_fc2.bias",
            "critic_hl.weight",
            "aux_eor_hp.weight",
            "aux_eor_ko.bias",
            "aux_char_surv.weight",
        ] {
            assert!(
                is_v9_metal_allowed_unused_key(ok),
                "expected allowed unused key: {ok}"
            );
        }
        for bad in [
            "full_bus96.bus_in.weight",
            "r0_compiler.deck_queries",
            "unknown_head.weight",
            "blocks.0.attn.qkv.weight",
        ] {
            assert!(
                !is_v9_metal_allowed_unused_key(bad),
                "expected unexpected key rejection: {bad}"
            );
        }
    }
}
