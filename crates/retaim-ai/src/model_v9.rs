// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Pure-Rust Burn 0.22 `RetaimNetV9` (`v9.0-gts-core`) inference architecture:
// - Baked `GTS-IR-Net` semantics (optional; default OFF in Arm B / locked `v9-Deep`; **0.000 ms** GNN overhead).
// - Full `96 -> 32-ch -> Core 32` `GTS-Sheaf-Bus` (`FullBus96Pass`) with `(prio_side, zone_prio, fifo)`.
// - Lean `R0-DeckCompiler [30]` (6-char `R0HyperNet` + 1-hop Deck Bus + `4x30` cross-attention).
// - `v9-Deep`: `L=8, 3C+4S+8F` explicit schedule (+ optional Kimi Block-Delta `AttnRes (G=4)`, default OFF in locked `v9-Deep`).
// - GEMM-fused `ADT([cls, z_speed])` FFN modulation in `[0.5, 1.5]`.
// - Baked FP32 radial soft-cap on `id_emb.weight` (applied once on load if `id_emb_baked == "false"`).
// - Training-only heads (`gts_encoder.*`, `critic_opp_hand_`, `critic_win_iaac.`, `nrs_head.`,
//   `r0_speed_head.`, `r0_first_ko_head.`, `r0_duel_oracle_head.`) are cleanly skipped on load while
//   fail-closed checking every inference-critical tensor and hash.

use std::collections::HashMap;

use burn::config::Config;
use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};
use burn::tensor::{
    Bool, DType, FloatDType,
    activation::{log_softmax, relu, sigmoid, silu, softmax, tanh},
    module::attention as burn_attention,
    ops::AttentionModuleOptions,
};
use retaim_core::action::PLAY_TARGETS_PER_CARD;
use retaim_core::encoder::{
    ACTIVE_SKILLS_TOK_START, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS, GLOBAL_CLS_TOK_IDX,
    GLOBAL_FEAT_DIM, HAND_BANK_FEAT_END, HAND_BANK_FEAT_START, MY_CHARS_TOK_START,
    MY_HANDS_TOK_START, MY_SUPPORTS_TOK_START, NUM_ENTITY_TOKENS, OPP_CHARS_TOK_START,
    OPP_SUMMONS_TOK_START, PRIVILEGED_DIM, REGISTER_TOK_IDX, STATIC_SEM_DIM, TOKEN_FEAT_DIM,
    VOCAB_SIZE, build_dense_to_vocab_lut,
};
use retaim_core::generated_schema::{
    HISTORY_TOK_START, MY_CHAR_STATUS_TOK_START, MY_COMBAT_STATUS_TOK_START, MY_SUMMONS_TOK_START,
    OPP_ACTIVE_SKILLS_TOK_START, OPP_CHAR_STATUS_TOK_START, OPP_COMBAT_STATUS_TOK_START,
    OPP_DECK_TOK_IDX, OPP_KNOWN_HAND_TOK_START, OPP_SUPPORTS_TOK_START, SELECT_CANDS_TOK_START,
};
use retaim_core::v2::generated::vocab::{
    THREAT_BUCKET_PREFIX_HASH, VOCAB_ACTIVE_LEN, VOCAB_HASH, VOCAB_PREFIX_HASH,
};
use retaim_core::v2::gts_bus::{GTS_BUS_DIM, build_gts_bus_v9_tables, gts_bus_v9_prefix_hash};
use retaim_core::v2::gts_ir::gts_ir_schema_hash;
use retaim_env::SAFETENSORS_DIMS_STR;

use crate::model::{
    ACTIVE_SKILLS_ALL_LEN, CHAR_EQUIP_IN_DIM, EMB_DIM, ForwardAllOut, HEAD_META_DIM, HL_NUM_BINS,
    INNATE_SKILLS_LEN, MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN, MY_CHARS_LEN, MY_HANDS_LEN,
    MY_SUMMONS_CTX_START, MY_SUMMONS_LEN, MY_SUPPORTS_LEN, OPP_CHARS_LEN, OPP_SUMMONS_LEN,
    PTR_CTX_LEN, PTR_DIM, ResReLuSqBlock, SELECT_CANDS_CTX_START, SELECT_CANDS_LEN, SplitKMode,
    TOKEN_IN_DIM, TOTAL_CHARS_LEN, cast_f32, fast_rms_norm, fast_rms_norm_swap12,
    fused_5bank_pointer_scores, layer_schedule, linear_2d, linear_3d, masked_live_core_mean,
    read_safetensors_header, safetensors_metadata, split_k_mode,
};
use crate::model_v7::{BurnSearchModel, parse_meta_bool, parse_meta_usize};

/// Exact `__metadata__["arch"]` string exported by `train/retaim_train/model_v9.py`.
pub const ARCH_V9_NAME: &str = "v9.0-gts-core";
pub const BUS_CHANNELS_V9: usize = GTS_BUS_DIM;
pub const R0_SPEED_DIM: usize = 64;
pub const MY_DECK_TOK_IDX: usize = retaim_core::encoder::MY_DECK_TOK_IDX;
pub const MY_DECK_SLOTS: usize = retaim_core::encoder::MY_DECK_SLOTS;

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

pub const V9_TRAIN_ONLY_PREFIXES: &[&str] = &[
    "gts_encoder.",
    "critic_opp_hand_",
    "critic_win_iaac.",
    "nrs_head.",
    "r0_speed_head.",
    "r0_first_ko_head.",
    "r0_duel_oracle_head.",
];

/// Row-wise FP32 radial soft-cap: `w / sqrt(1 + ||w||^2 / r^2)`.
fn radial_soft_cap_f32_inplace(data: &mut [f32], rows: usize, cols: usize, radius: f32) {
    let r2_inv = 1.0f32 / (radius * radius);
    for r in 0..rows {
        let row = &mut data[r * cols..(r + 1) * cols];
        let norm_sq: f32 = row.iter().map(|&v| v * v).sum();
        let scale = (1.0f32 + norm_sq * r2_inv).sqrt().recip();
        for v in row {
            *v *= scale;
        }
    }
}

#[inline]
pub fn is_v9_train_only_key(key: &str) -> bool {
    V9_TRAIN_ONLY_PREFIXES.iter().any(|p| key.starts_with(p))
}

#[inline]
pub fn layer_schedule_v9(layer: usize, n_layers: usize) -> (bool, bool) {
    if n_layers == 8 {
        V9_DEEP_L8_SCHEDULE[layer]
    } else {
        layer_schedule(layer, n_layers)
    }
}

/// Exact `[96, 3]` `(prio_side, zone_prio, fifo)` table matching `model_v9.py::_build_bus96_prio_feat`.
fn build_bus96_prio_feat() -> [f32; NUM_ENTITY_TOKENS * 3] {
    let mut out = [0.0f32; NUM_ENTITY_TOKENS * 3];
    let mut fill = |start: usize, len: usize, side: f32, zone_prio: f32, fifo: bool| {
        for i in 0..len {
            let base = (start + i) * 3;
            out[base] = side;
            out[base + 1] = zone_prio;
            out[base + 2] = if fifo && len > 1 {
                (i as f32) / ((len - 1) as f32)
            } else {
                0.0
            };
        }
    };
    fill(MY_CHARS_TOK_START, MY_CHARS_LEN, 1.0, 1.0, true);
    fill(OPP_CHARS_TOK_START, OPP_CHARS_LEN, -1.0, 1.0, true);
    fill(MY_HANDS_TOK_START, MY_HANDS_LEN, 1.0, 0.3, true);
    fill(
        ACTIVE_SKILLS_TOK_START,
        ACTIVE_SKILLS_ALL_LEN,
        1.0,
        0.9,
        true,
    );
    fill(MY_SUPPORTS_TOK_START, MY_SUPPORTS_LEN, 1.0, 0.6, true);
    fill(OPP_SUMMONS_TOK_START, OPP_SUMMONS_LEN, -1.0, 0.5, true);
    fill(GLOBAL_CLS_TOK_IDX, 1, 0.0, 0.0, false);
    fill(MY_DECK_TOK_IDX, 1, 1.0, 0.1, false);
    fill(REGISTER_TOK_IDX, 1, 0.0, 0.0, false);
    fill(SELECT_CANDS_TOK_START, SELECT_CANDS_LEN, 1.0, 0.2, true);
    fill(MY_SUMMONS_TOK_START, MY_SUMMONS_LEN, 1.0, 0.5, true);
    fill(OPP_SUPPORTS_TOK_START, 4, -1.0, 0.6, true);
    fill(OPP_ACTIVE_SKILLS_TOK_START, 4, -1.0, 0.85, true);
    fill(MY_COMBAT_STATUS_TOK_START, 8, 1.0, 0.75, true);
    fill(OPP_COMBAT_STATUS_TOK_START, 8, -1.0, 0.75, true);
    fill(MY_CHAR_STATUS_TOK_START, 6, 1.0, 0.7, true);
    fill(OPP_CHAR_STATUS_TOK_START, 6, -1.0, 0.7, true);
    fill(OPP_KNOWN_HAND_TOK_START, 4, -1.0, 0.25, true);
    fill(HISTORY_TOK_START, 14, 0.0, -0.2, true);
    fill(OPP_DECK_TOK_IDX, 1, -1.0, 0.1, false);
    out
}

fn parse_meta_f32(meta: &HashMap<String, String>, key: &str, path: &str) -> Result<f32, String> {
    let raw = meta
        .get(key)
        .ok_or_else(|| format!("safetensors missing required `{key}` metadata in {path}"))?;
    raw.parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("safetensors invalid float `{key}` metadata `{raw}` in {path}"))
}

#[derive(Config, Debug)]
pub struct RetaimNetV9Config {
    #[config(default = 8192)]
    pub vocab_size: usize,
    #[config(default = 384)]
    pub d_model: usize,
    #[config(default = 6)]
    pub n_heads: usize,
    #[config(default = 8)]
    pub n_layers: usize,
    #[config(default = true)]
    pub use_relu_sq: bool,
    #[config(default = 2)]
    pub ffn_mult: usize,
    #[config(default = 0)]
    pub actor_h3_blocks: usize,
    #[config(default = 1)]
    pub critic_h3_blocks: usize,
    #[config(default = true)]
    pub use_gts_ir_net: bool,
    #[config(default = true)]
    pub use_block_attnres: bool,
    #[config(default = 4)]
    pub attnres_groups: usize,
    #[config(default = true)]
    pub use_full_bus96: bool,
    #[config(default = true)]
    pub use_r0_deck_compiler: bool,
    #[config(default = true)]
    pub use_adt_modes: bool,
    #[config(default = 32)]
    pub bus_channels: usize,
    #[config(default = 192)]
    pub r0_d_model: usize,
    #[config(default = 4)]
    pub r0_n_heads: usize,
    #[config(default = 2)]
    pub r0_n_layers: usize,
    #[config(default = 4)]
    pub adt_num_modes: usize,
    #[config(default = 1.5)]
    pub id_soft_cap_radius: f32,
}

impl RetaimNetV9Config {
    /// Parse and fail-closed validate a `RetaimNetV9Config` from `.safetensors` `__metadata__`.
    pub fn from_safetensors_meta(
        meta: &HashMap<String, String>,
        path: &str,
    ) -> Result<Self, String> {
        let arch = meta
            .get("arch")
            .ok_or_else(|| format!("safetensors missing required `arch` metadata in {path}"))?;
        if arch != ARCH_V9_NAME {
            return Err(format!(
                "safetensors arch mismatch in {path}: saved=`{arch}` expected=`{ARCH_V9_NAME}`"
            ));
        }

        let expected_vh = format!("{VOCAB_HASH:#018x}");
        let vh = meta.get("vocab_hash").ok_or_else(|| {
            format!("safetensors missing required `vocab_hash` metadata in {path}")
        })?;
        if vh != &expected_vh {
            return Err(format!(
                "safetensors vocab_hash mismatch in {path}: saved=`{vh}` expected=`{expected_vh}`"
            ));
        }

        let expected_ph = format!("{VOCAB_PREFIX_HASH:#018x}");
        let ph = meta.get("vocab_prefix_hash").ok_or_else(|| {
            format!("safetensors missing required `vocab_prefix_hash` metadata in {path}")
        })?;
        if ph != &expected_ph {
            return Err(format!(
                "safetensors vocab_prefix_hash mismatch in {path}: saved=`{ph}` expected=`{expected_ph}`"
            ));
        }

        let expected_val_len = (VOCAB_ACTIVE_LEN + 1).to_string();
        let val_len = meta.get("vocab_active_len").ok_or_else(|| {
            format!("safetensors missing required `vocab_active_len` metadata in {path}")
        })?;
        if val_len != &expected_val_len {
            return Err(format!(
                "safetensors vocab_active_len mismatch in {path}: saved=`{val_len}` expected=`{expected_val_len}`"
            ));
        }

        let expected_sh = format!("{:#018x}", gts_ir_schema_hash());
        let sh = meta.get("gts_ir_schema_hash").ok_or_else(|| {
            format!("safetensors missing required `gts_ir_schema_hash` metadata in {path}")
        })?;
        if sh != &expected_sh {
            return Err(format!(
                "safetensors gts_ir_schema_hash mismatch in {path}: saved=`{sh}` expected=`{expected_sh}`"
            ));
        }

        let expected_enc_sh = format!("{:#018x}", retaim_core::generated_schema::SCHEMA_HASH);
        let enc_sh = meta.get("schema_hash").ok_or_else(|| {
            format!("safetensors missing required `schema_hash` metadata in {path}")
        })?;
        if enc_sh != &expected_enc_sh {
            return Err(format!(
                "safetensors schema_hash mismatch in {path}: saved=`{enc_sh}` expected=`{expected_enc_sh}`"
            ));
        }

        let expected_tb_ph = format!("{THREAT_BUCKET_PREFIX_HASH:#018x}");
        let tb_ph = meta.get("threat_bucket_prefix_hash").ok_or_else(|| {
            format!("safetensors missing required `threat_bucket_prefix_hash` metadata in {path}")
        })?;
        if tb_ph != &expected_tb_ph {
            return Err(format!(
                "safetensors threat_bucket_prefix_hash mismatch in {path}: saved=`{tb_ph}` expected=`{expected_tb_ph}`"
            ));
        }

        let expected_bus_ph = format!("{:#018x}", gts_bus_v9_prefix_hash());
        let bus_ph = meta.get("gts_bus_prefix_hash").ok_or_else(|| {
            format!("safetensors missing required `gts_bus_prefix_hash` metadata in {path}")
        })?;
        if bus_ph != &expected_bus_ph {
            return Err(format!(
                "safetensors gts_bus_prefix_hash mismatch in {path}: saved=`{bus_ph}` expected=`{expected_bus_ph}`"
            ));
        }

        let dims = meta
            .get("dims")
            .ok_or_else(|| format!("safetensors missing required `dims` metadata in {path}"))?;
        if dims != SAFETENSORS_DIMS_STR {
            return Err(format!(
                "safetensors dims mismatch in {path}: saved=`{dims}` expected=`{SAFETENSORS_DIMS_STR}`"
            ));
        }

        let _id_emb_baked = parse_meta_bool(meta, "id_emb_baked", path)?;

        let d_model = parse_meta_usize(meta, "d_model", path)?;
        let n_heads = parse_meta_usize(meta, "n_heads", path)?;
        let n_layers = parse_meta_usize(meta, "n_layers", path)?;
        let use_relu_sq = parse_meta_bool(meta, "use_relu_sq", path)?;
        let ffn_mult = parse_meta_usize(meta, "ffn_mult", path)?;
        let actor_h3_blocks = parse_meta_usize(meta, "actor_h3_blocks", path)?;
        let critic_h3_blocks = parse_meta_usize(meta, "critic_h3_blocks", path)?;
        let use_gts_ir_net = parse_meta_bool(meta, "use_gts_ir_net", path)?;
        let use_block_attnres = parse_meta_bool(meta, "use_block_attnres", path)?;
        let attnres_groups = parse_meta_usize(meta, "attnres_groups", path)?;
        let use_full_bus96 = parse_meta_bool(meta, "use_full_bus96", path)?;
        let use_r0_deck_compiler = parse_meta_bool(meta, "use_r0_deck_compiler", path)?;
        let use_adt_modes = parse_meta_bool(meta, "use_adt_modes", path)?;
        let bus_channels = parse_meta_usize(meta, "bus_channels", path)?;
        let r0_d_model = parse_meta_usize(meta, "r0_d_model", path)?;
        let r0_n_heads = parse_meta_usize(meta, "r0_n_heads", path)?;
        let r0_n_layers = parse_meta_usize(meta, "r0_n_layers", path)?;
        let adt_num_modes = parse_meta_usize(meta, "adt_num_modes", path)?;
        let id_soft_cap_radius = parse_meta_f32(meta, "id_soft_cap_radius", path)?;

        if d_model == 0 || n_heads == 0 || n_layers == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(format!(
                "safetensors {path} invalid v9 dims: d_model={d_model} n_heads={n_heads} n_layers={n_layers}"
            ));
        }
        if ffn_mult < 1 {
            return Err(format!(
                "safetensors {path} invalid `ffn_mult`={ffn_mult} (must be >= 1)"
            ));
        }
        if use_block_attnres && (attnres_groups == 0 || n_layers < 2) {
            return Err(format!(
                "safetensors {path} invalid BlockAttnRes config: groups={attnres_groups} n_layers={n_layers}"
            ));
        }
        if (use_full_bus96 || use_r0_deck_compiler) && bus_channels != BUS_CHANNELS_V9 {
            return Err(format!(
                "safetensors {path} unsupported `bus_channels`={bus_channels} (SSOT gts_bus requires {BUS_CHANNELS_V9})"
            ));
        }
        if use_r0_deck_compiler
            && (r0_d_model == 0
                || r0_n_heads == 0
                || !r0_d_model.is_multiple_of(r0_n_heads)
                || r0_n_layers == 0)
        {
            return Err(format!(
                "safetensors {path} invalid R0DeckCompiler dims: r0_d_model={r0_d_model} r0_n_heads={r0_n_heads} r0_n_layers={r0_n_layers}"
            ));
        }
        if use_adt_modes && adt_num_modes == 0 {
            return Err(format!(
                "safetensors {path} invalid `adt_num_modes`=0 when `use_adt_modes=true`"
            ));
        }
        if id_soft_cap_radius < 0.0 {
            return Err(format!(
                "safetensors {path} invalid `id_soft_cap_radius`={id_soft_cap_radius}"
            ));
        }

        Ok(Self::new()
            .with_d_model(d_model)
            .with_n_heads(n_heads)
            .with_n_layers(n_layers)
            .with_use_relu_sq(use_relu_sq)
            .with_ffn_mult(ffn_mult)
            .with_actor_h3_blocks(actor_h3_blocks)
            .with_critic_h3_blocks(critic_h3_blocks)
            .with_use_gts_ir_net(use_gts_ir_net)
            .with_use_block_attnres(use_block_attnres)
            .with_attnres_groups(attnres_groups)
            .with_use_full_bus96(use_full_bus96)
            .with_use_r0_deck_compiler(use_r0_deck_compiler)
            .with_use_adt_modes(use_adt_modes)
            .with_bus_channels(bus_channels)
            .with_r0_d_model(r0_d_model)
            .with_r0_n_heads(r0_n_heads)
            .with_r0_n_layers(r0_n_layers)
            .with_adt_num_modes(adt_num_modes)
            .with_id_soft_cap_radius(id_soft_cap_radius))
    }

    pub fn init(&self, device: &Device) -> RetaimNetV9 {
        assert!(self.n_layers >= 1, "RetaimNetV9 requires n_layers >= 1");
        assert!(
            self.d_model.is_multiple_of(self.n_heads.max(1)),
            "d_model must be divisible by n_heads"
        );
        let d = self.d_model;
        let n_heads = self.n_heads.max(1);
        let head_dim = d / n_heads;
        let vocab_size = self.vocab_size.max(1);
        let d_pwin = (d / 2).max(1);

        let dense_lut = build_dense_to_vocab_lut();
        let dense_to_vocab = Tensor::<1, Int>::from_data(dense_lut.as_slice(), device);

        let mut mull_bits = [0.0f32; MULLIGAN_HAND_LEN * MULLIGAN_MASKS_LEN];
        for i in 0..MULLIGAN_HAND_LEN {
            for m in 0..MULLIGAN_MASKS_LEN {
                mull_bits[i * MULLIGAN_MASKS_LEN + m] = if ((m >> i) & 1) != 0 { 1.0 } else { 0.0 };
            }
        }
        let mulligan_bits = Tensor::<1>::from_data(mull_bits.as_slice(), device)
            .reshape([MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN]);

        let prio_raw = build_bus96_prio_feat();
        let bus96_prio_feat =
            Tensor::<1>::from_data(prio_raw.as_slice(), device).reshape([NUM_ENTITY_TOKENS, 3]);

        let (bus_prod, bus_cons) = if self.use_full_bus96 || self.use_r0_deck_compiler {
            let (raw_prod, raw_cons) = build_gts_bus_v9_tables();
            (
                Tensor::<1>::from_data(raw_prod.as_slice(), device)
                    .reshape([VOCAB_SIZE, BUS_CHANNELS_V9]),
                Tensor::<1>::from_data(raw_cons.as_slice(), device)
                    .reshape([VOCAB_SIZE, BUS_CHANNELS_V9]),
            )
        } else {
            (
                Tensor::<2>::zeros([1, 1], device),
                Tensor::<2>::zeros([1, 1], device),
            )
        };

        let gts_sem = EmbeddingConfig::new(VOCAB_SIZE, STATIC_SEM_DIM).init(device);
        let id_emb = EmbeddingConfig::new(vocab_size, EMB_DIM).init(device);
        let equip_slot_emb = EmbeddingConfig::new(4, EMB_DIM).init(device);

        let sheaf_equip = SheafEquipRestrictionV9::new(d, CHAR_EQUIP_IN_DIM, device);
        let full_bus96 = self
            .use_full_bus96
            .then(|| FullBus96Pass::new(d, self.bus_channels, device));
        let r0_compiler = self.use_r0_deck_compiler.then(|| {
            R0DeckCompiler::new(
                d,
                self.r0_d_model,
                self.r0_n_heads,
                self.r0_n_layers,
                self.bus_channels,
                self.use_relu_sq,
                device,
            )
        });

        let global_fc = LinearConfig::new(GLOBAL_FEAT_DIM, d).init(device);
        let token_fc = LinearConfig::new(TOKEN_IN_DIM, d)
            .with_bias(false)
            .init(device);
        let core_pos_emb = EmbeddingConfig::new(CORE_TOKENS, d).init(device);
        let ctx_pos_emb = EmbeddingConfig::new(CONTEXT_TOKENS, d).init(device);
        let cross_kv = LinearConfig::new(d, d * 2).with_bias(false).init(device);

        let (adt_mode_router, adt_mod_fused) = if self.use_adt_modes {
            (
                Some(LinearConfig::new(d + R0_SPEED_DIM, self.adt_num_modes).init(device)),
                Some(
                    LinearConfig::new(self.adt_num_modes, self.n_layers * d)
                        .with_bias(false)
                        .init(device),
                ),
            )
        } else {
            (None, None)
        };

        let block_attnres = (self.use_block_attnres && self.n_layers >= 2)
            .then(|| BlockAttnRes::new(d, self.n_layers, self.attnres_groups, device));

        let blocks = (0..self.n_layers)
            .map(|i| {
                let (has_cross, has_self) = layer_schedule_v9(i, self.n_layers);
                HybridBlockV9::new(
                    d,
                    n_heads,
                    self.use_relu_sq,
                    self.ffn_mult,
                    has_cross,
                    has_self,
                    device,
                )
            })
            .collect();

        let ptr_ctx_q = LinearConfig::new(d, d).with_bias(false).init(device);
        let ptr_ctx_gate = LinearConfig::new(d, n_heads).with_bias(false).init(device);
        let ptr_ctx_o = LinearConfig::new(d, d).with_bias(false).init(device);
        let ctx_fc = LinearConfig::new(d * 3, d).init(device);

        let actor_h3 = (0..self.actor_h3_blocks)
            .map(|_| ResReLuSqBlock::new(d, d * 2, device))
            .collect();
        let critic_h3 = (0..self.critic_h3_blocks)
            .map(|_| ResReLuSqBlock::new(d, d * 2, device))
            .collect();

        let ptr_switch = LinearConfig::new(d, 1).with_bias(false).init(device);
        let ptr_skill = LinearConfig::new(d, 1).with_bias(false).init(device);
        let ptr_card_q = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_hand_scalars = LinearConfig::new(d, 2).with_bias(false).init(device);
        let ptr_my_char_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_opp_char_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_my_supp_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_my_summ_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_opp_summ_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_mulligan = LinearConfig::new(d, 1).with_bias(false).init(device);
        let ptr_select_q = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let ptr_select_k = LinearConfig::new(d, PTR_DIM).with_bias(false).init(device);
        let head_meta = LinearConfig::new(d, HEAD_META_DIM).init(device);

        let pwin_fc1 = LinearConfig::new(d, d_pwin).init(device);
        let pwin_fc2 = LinearConfig::new(d_pwin, 1).init(device);
        let belief_fc1 = LinearConfig::new(d, d).init(device);
        let belief_fc2 = LinearConfig::new(d, PRIVILEGED_DIM).init(device);

        let static_in_dim = if self.use_r0_deck_compiler {
            d
        } else {
            CHAR_EQUIP_IN_DIM * 2
        };
        let belief_static_fc1 = LinearConfig::new(static_in_dim, 64).init(device);
        let belief_static_fc2 = LinearConfig::new(64, PRIVILEGED_DIM).init(device);

        let critic_fc1 = LinearConfig::new(d + PRIVILEGED_DIM, d).init(device);
        let critic_hl = LinearConfig::new(d, HL_NUM_BINS).init(device);
        let critic_win = LinearConfig::new(d, 1).init(device);

        let aux_eor_hp = LinearConfig::new(d, 1).init(device);
        let aux_eor_ko = LinearConfig::new(d, 2).init(device);
        let aux_char_surv = LinearConfig::new(d, 1).init(device);

        RetaimNetV9 {
            dense_to_vocab,
            mulligan_bits,
            bus_prod,
            bus_cons,
            bus96_prio_feat,
            gts_sem,
            id_emb,
            equip_slot_emb,
            sheaf_equip,
            full_bus96,
            r0_compiler,
            global_fc,
            token_fc,
            core_pos_emb,
            ctx_pos_emb,
            cross_kv,
            adt_mode_router,
            adt_mod_fused,
            block_attnres,
            blocks,
            ptr_ctx_q,
            ptr_ctx_gate,
            ptr_ctx_o,
            ctx_fc,
            actor_h3,
            critic_h3,
            ptr_switch,
            ptr_skill,
            ptr_card_q,
            ptr_hand_scalars,
            ptr_my_char_k,
            ptr_opp_char_k,
            ptr_my_supp_k,
            ptr_my_summ_k,
            ptr_opp_summ_k,
            ptr_mulligan,
            ptr_select_q,
            ptr_select_k,
            head_meta,
            pwin_fc1,
            pwin_fc2,
            belief_fc1,
            belief_fc2,
            belief_static_fc1,
            belief_static_fc2,
            critic_fc1,
            critic_hl,
            critic_win,
            aux_eor_hp,
            aux_eor_ko,
            aux_char_surv,
            d_model: d,
            n_heads,
            head_dim,
            n_layers: self.n_layers,
            use_relu_sq: self.use_relu_sq,
            ffn_mult: self.ffn_mult,
            actor_h3_blocks: self.actor_h3_blocks,
            critic_h3_blocks: self.critic_h3_blocks,
            use_gts_ir_net: self.use_gts_ir_net,
            use_block_attnres: self.use_block_attnres && self.n_layers >= 2,
            attnres_groups: self.attnres_groups,
            use_full_bus96: self.use_full_bus96,
            use_r0_deck_compiler: self.use_r0_deck_compiler,
            use_adt_modes: self.use_adt_modes,
            bus_channels: self.bus_channels,
            r0_d_model: self.r0_d_model,
            r0_n_heads: self.r0_n_heads,
            r0_n_layers: self.r0_n_layers,
            adt_num_modes: self.adt_num_modes,
            id_soft_cap_radius: self.id_soft_cap_radius,
            ptr_scale: (PTR_DIM as f32).sqrt().recip(),
        }
    }
}

#[derive(Module, Debug)]
struct SheafEquipRestrictionV9 {
    w_r: Linear,
    w_v: Linear,
}

impl SheafEquipRestrictionV9 {
    fn new(d_model: usize, equip_in_dim: usize, device: &Device) -> Self {
        Self {
            w_r: LinearConfig::new(d_model + equip_in_dim, d_model)
                .with_bias(false)
                .init(device),
            w_v: LinearConfig::new(equip_in_dim, d_model)
                .with_bias(false)
                .init(device),
        }
    }

    #[inline]
    fn forward(
        &self,
        h_chars: Tensor<3>,
        eq_in: Tensor<4>,
        eq_present: Tensor<4>,
        split_k: SplitKMode,
    ) -> Tensor<3> {
        let [bsz, n_chars, d] = h_chars.dims();
        let n_slots = eq_in.dims()[2];
        let eq_dim = eq_in.dims()[3];
        let n_flat = bsz * n_chars * n_slots;
        let h_c_exp = h_chars
            .clone()
            .unsqueeze_dim::<4>(2)
            .expand([bsz, n_chars, n_slots, d]);
        let r_in = Tensor::cat(vec![h_c_exp, eq_in.clone()], 3).reshape([n_flat, d + eq_dim]);
        let r_ce = tanh(linear_2d(&self.w_r, r_in, split_k)).reshape([bsz, n_chars, n_slots, d]);
        let v_ce = linear_2d(&self.w_v, eq_in.reshape([n_flat, eq_dim]), split_k)
            .reshape([bsz, n_chars, n_slots, d]);
        let delta_c = ((r_ce * v_ce) * eq_present)
            .sum_dim(2)
            .reshape([bsz, n_chars, d]);
        h_chars + delta_c
    }
}

#[derive(Module, Debug)]
struct FullBus96Pass {
    bus_in: Linear,
    bus_prio_proj: Linear,
    bus_gate: Linear,
    bus_out: Linear,
    bus_channels: usize,
    inv_scale: f32,
}

impl FullBus96Pass {
    fn new(d_model: usize, bus_channels: usize, device: &Device) -> Self {
        let d_bus = (d_model / 2).max(16);
        Self {
            bus_in: LinearConfig::new(d_model, d_bus)
                .with_bias(false)
                .init(device),
            bus_prio_proj: LinearConfig::new(3, d_bus).with_bias(false).init(device),
            bus_gate: LinearConfig::new(d_model, bus_channels).init(device),
            bus_out: LinearConfig::new(d_bus, d_model)
                .with_bias(false)
                .init(device),
            bus_channels,
            inv_scale: (NUM_ENTITY_TOKENS as f32).sqrt().recip(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward(
        &self,
        core: Tensor<3>,
        ctx_tok: Tensor<3>,
        all_vocab_ids: Tensor<2, Int>,
        all_present: Tensor<3>,
        bus_prod_table: &Tensor<2>,
        bus_cons_table: &Tensor<2>,
        prio_feat: &Tensor<2>,
        w_dtype: FloatDType,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> Tensor<3> {
        let [bsz, _, _] = core.dims();
        let max_id = (bus_prod_table.dims()[0].saturating_sub(1)) as i64;
        let core_ids = all_vocab_ids
            .clone()
            .slice([0..bsz, 0..CORE_TOKENS])
            .clamp(0, max_id)
            .reshape([bsz * CORE_TOKENS]);
        let ctx_ids = all_vocab_ids
            .slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS])
            .clamp(0, max_id)
            .reshape([bsz * CONTEXT_TOKENS]);

        let cast_match = |t: Tensor<3>| -> Tensor<3> {
            if t.dtype() != DType::from(w_dtype) {
                t.cast(w_dtype)
            } else {
                t
            }
        };
        let pres_core = all_present.clone().slice([0..bsz, 0..CORE_TOKENS, 0..1]);
        let pres_ctx = all_present.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..1]);

        let p_core = cast_match(bus_prod_table.clone().select(0, core_ids.clone()).reshape([
            bsz,
            CORE_TOKENS,
            self.bus_channels,
        ])) * pres_core.clone();
        let p_ctx = cast_match(bus_prod_table.clone().select(0, ctx_ids).reshape([
            bsz,
            CONTEXT_TOKENS,
            self.bus_channels,
        ])) * pres_ctx;
        let c_core = cast_match(bus_cons_table.clone().select(0, core_ids).reshape([
            bsz,
            CORE_TOKENS,
            self.bus_channels,
        ])) * pres_core;

        let h_core = fast_rms_norm(core.clone(), pure_f16_infer);
        let h_ctx = fast_rms_norm(ctx_tok, pure_f16_infer);
        let prio_src = if prio_feat.dtype() != DType::from(w_dtype) {
            prio_feat.clone().cast(w_dtype)
        } else {
            prio_feat.clone()
        };
        let prio = linear_2d(&self.bus_prio_proj, prio_src, split_k); // [96, d_bus]
        let d_bus = prio.dims()[1];
        let prio_core = prio
            .clone()
            .slice([0..CORE_TOKENS, 0..d_bus])
            .unsqueeze_dim::<3>(0);
        let prio_ctx = prio
            .slice([CORE_TOKENS..NUM_ENTITY_TOKENS, 0..d_bus])
            .unsqueeze_dim::<3>(0);

        let v_prod_core = linear_3d(&self.bus_in, h_core.clone(), split_k) + prio_core;
        let v_prod_ctx = linear_3d(&self.bus_in, h_ctx, split_k) + prio_ctx;

        let bus_state = (p_core.swap_dims(1, 2).matmul(v_prod_core)
            + p_ctx.swap_dims(1, 2).matmul(v_prod_ctx))
        .mul_scalar(self.inv_scale);
        let gate = sigmoid(linear_3d(&self.bus_gate, h_core, split_k));
        let bus_read = (c_core * gate).matmul(bus_state);
        core + linear_3d(&self.bus_out, bus_read, split_k)
    }
}

#[derive(Module, Debug)]
struct BlockAttnRes {
    depth_queries: Param<Tensor<2>>, // [L-1, d]
    out_query: Param<Tensor<1>>,     // [d]
    group_size: usize,
}

impl BlockAttnRes {
    fn new(d_model: usize, n_layers: usize, groups: usize, device: &Device) -> Self {
        let g = groups.max(1);
        let group_size = (n_layers / g).max(1);
        Self {
            depth_queries: Param::from_tensor(Tensor::zeros([n_layers - 1, d_model], device)),
            out_query: Param::from_tensor(Tensor::zeros([d_model], device)),
            group_size,
        }
    }

    #[inline]
    fn aggregate(sources: &[Tensor<3>], query: Tensor<1>, out_dtype: FloatDType) -> Tensor<3> {
        if sources.len() == 1 {
            return sources[0].clone();
        }
        let s_cnt = sources.len();
        let [bsz, seq, d] = sources[0].dims();
        let v: Tensor<4> = Tensor::stack(
            sources
                .iter()
                .map(|t| {
                    if t.dtype() != DType::F32 {
                        t.clone().cast(FloatDType::F32)
                    } else {
                        t.clone()
                    }
                })
                .collect(),
            0,
        ); // [S, B, T, d]
        let k = fast_rms_norm(v.clone(), false);
        let q = query.cast(FloatDType::F32).reshape([1, 1, 1, d]);
        let logits = (k * q).sum_dim(3); // [S, B, T, 1]
        let alpha = softmax(logits, 0);
        let out_f32 = (alpha * v).sum_dim(0).reshape([bsz, seq, d]);
        debug_assert_eq!(s_cnt, sources.len());
        if out_f32.dtype() != DType::from(out_dtype) {
            out_f32.cast(out_dtype)
        } else {
            out_f32
        }
    }
}

#[derive(Module, Debug)]
struct R0BlockV9 {
    qkv: Linear,
    self_gate: Linear,
    o_proj: Linear,
    relu_fc1: Option<Linear>,
    relu_fc2: Option<Linear>,
    gate_up: Option<Linear>,
    down: Option<Linear>,
    n_heads: usize,
    head_dim: usize,
}

impl R0BlockV9 {
    fn new(d_m: usize, n_heads: usize, use_relu_sq: bool, device: &Device) -> Self {
        let n_heads = n_heads.max(1);
        let head_dim = (d_m / n_heads).max(1);
        let d_ff = d_m * 2;
        let (relu_fc1, relu_fc2, gate_up, down) = if use_relu_sq {
            (
                Some(LinearConfig::new(d_m, d_ff).with_bias(false).init(device)),
                Some(LinearConfig::new(d_ff, d_m).with_bias(false).init(device)),
                None,
                None,
            )
        } else {
            (
                None,
                None,
                Some(
                    LinearConfig::new(d_m, d_ff * 2)
                        .with_bias(false)
                        .init(device),
                ),
                Some(LinearConfig::new(d_ff, d_m).with_bias(false).init(device)),
            )
        };
        Self {
            qkv: LinearConfig::new(d_m, d_m * 3)
                .with_bias(false)
                .init(device),
            self_gate: LinearConfig::new(d_m, n_heads)
                .with_bias(false)
                .init(device),
            o_proj: LinearConfig::new(d_m, d_m).with_bias(false).init(device),
            relu_fc1,
            relu_fc2,
            gate_up,
            down,
            n_heads,
            head_dim,
        }
    }

    #[inline]
    fn forward(&self, mut x: Tensor<3>, pure_f16_infer: bool, split_k: SplitKMode) -> Tensor<3> {
        let [bsz, seq, d] = x.dims();
        let h_s = fast_rms_norm(x.clone(), pure_f16_infer);
        let mut parts = linear_3d(&self.qkv, h_s.clone(), split_k).chunk(3, 2);
        let v_raw = parts.pop().unwrap();
        let k_raw = parts.pop().unwrap();
        let q_raw = parts.pop().unwrap();
        let v = v_raw
            .reshape([bsz, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = fast_rms_norm_swap12(
            k_raw.reshape([bsz, seq, self.n_heads, self.head_dim]),
            pure_f16_infer,
        );
        let q = fast_rms_norm_swap12(
            q_raw.reshape([bsz, seq, self.n_heads, self.head_dim]),
            pure_f16_infer,
        );
        let attn_out =
            burn_attention(q, k, v, None, None, AttentionModuleOptions::default()).swap_dims(1, 2);
        let gate = sigmoid(linear_3d(&self.self_gate, h_s, split_k)).unsqueeze_dim::<4>(3);
        x = x + linear_3d(
            &self.o_proj,
            (attn_out * gate).reshape([bsz, seq, d]),
            split_k,
        );

        let h_f = fast_rms_norm(x.clone(), pure_f16_infer);
        let ff = match (&self.relu_fc1, &self.relu_fc2, &self.gate_up, &self.down) {
            (Some(fc1), Some(fc2), _, _) => {
                let r = relu(linear_3d(fc1, h_f, split_k));
                linear_3d(fc2, r.clone() * r, split_k)
            }
            (_, _, Some(gate_up), Some(down)) => {
                let mut gu = linear_3d(gate_up, h_f, split_k).chunk(2, 2);
                let up = gu.pop().unwrap();
                let gate = gu.pop().unwrap();
                linear_3d(down, silu(gate) * up, split_k)
            }
            _ => unreachable!(),
        };
        x + ff
    }
}

#[derive(Module, Debug)]
struct R0HyperNetV9 {
    id_proj: Linear,
    sem_proj: Linear,
    char_pos_emb: Embedding,
    blocks: Vec<R0BlockV9>,
    out_char_proj: Linear,
    out_matchup_proj: Linear,
}

impl R0HyperNetV9 {
    fn new(
        d_out: usize,
        d_m: usize,
        n_heads: usize,
        n_layers: usize,
        use_relu_sq: bool,
        device: &Device,
    ) -> Self {
        Self {
            id_proj: LinearConfig::new(EMB_DIM, d_m)
                .with_bias(false)
                .init(device),
            sem_proj: LinearConfig::new(STATIC_SEM_DIM, d_m)
                .with_bias(false)
                .init(device),
            char_pos_emb: EmbeddingConfig::new(TOTAL_CHARS_LEN, d_m).init(device),
            blocks: (0..n_layers)
                .map(|_| R0BlockV9::new(d_m, n_heads, use_relu_sq, device))
                .collect(),
            out_char_proj: LinearConfig::new(d_m, d_out).with_bias(false).init(device),
            out_matchup_proj: LinearConfig::new(d_m * 2, d_out).init(device),
        }
    }

    #[inline]
    fn forward(
        &self,
        id_vec: Tensor<3>,
        sem_vec: Tensor<3>,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> (Tensor<3>, Tensor<2>) {
        let mut h = silu(fast_rms_norm(
            linear_3d(&self.id_proj, id_vec, split_k) + linear_3d(&self.sem_proj, sem_vec, split_k),
            pure_f16_infer,
        ));
        h = h + self.char_pos_emb.weight.val().unsqueeze_dim::<3>(0);
        for blk in &self.blocks {
            h = blk.forward(h, pure_f16_infer, split_k);
        }
        let h_norm = fast_rms_norm(h, pure_f16_infer);
        let [bsz, _, d_m] = h_norm.dims();
        let z_char = linear_3d(&self.out_char_proj, h_norm.clone(), split_k);
        let my_mean = h_norm
            .clone()
            .slice([0..bsz, 0..MY_CHARS_LEN, 0..d_m])
            .mean_dim(1)
            .reshape([bsz, d_m]);
        let opp_mean = h_norm
            .slice([0..bsz, MY_CHARS_LEN..TOTAL_CHARS_LEN, 0..d_m])
            .mean_dim(1)
            .reshape([bsz, d_m]);
        let z_matchup = linear_2d(
            &self.out_matchup_proj,
            Tensor::cat(vec![my_mean, opp_mean], 1),
            split_k,
        );
        (z_char, z_matchup)
    }
}

#[derive(Module, Debug)]
struct R0DeckCompiler {
    char_compiler: R0HyperNetV9,
    deck_in_proj: Linear,
    deck_bus_in: Linear,
    deck_bus_gate: Linear,
    deck_bus_out: Linear,
    deck_queries: Param<Tensor<2>>, // [4, d_m]
    deck_q_proj: Linear,
    deck_kv_proj: Linear,
    deck_attn_gate: Linear,
    deck_attn_o: Linear,
    deck_out_proj: Linear,
    deck_matchup_proj: Linear,
    speed_proj: Linear,
    d_m: usize,
    n_heads: usize,
    head_dim: usize,
    bus_channels: usize,
    deck_bus_inv_scale: f32,
}

impl R0DeckCompiler {
    fn new(
        d_out: usize,
        d_m: usize,
        n_heads: usize,
        n_layers: usize,
        bus_channels: usize,
        use_relu_sq: bool,
        device: &Device,
    ) -> Self {
        let n_heads = n_heads.max(1);
        let d_bus_r0 = 64usize;
        Self {
            char_compiler: R0HyperNetV9::new(d_out, d_m, n_heads, n_layers, use_relu_sq, device),
            deck_in_proj: LinearConfig::new(CHAR_EQUIP_IN_DIM, d_m)
                .with_bias(false)
                .init(device),
            deck_bus_in: LinearConfig::new(d_m, d_bus_r0)
                .with_bias(false)
                .init(device),
            deck_bus_gate: LinearConfig::new(d_m, bus_channels).init(device),
            deck_bus_out: LinearConfig::new(d_bus_r0, d_m)
                .with_bias(false)
                .init(device),
            deck_queries: Param::from_tensor(Tensor::zeros([4, d_m], device)),
            deck_q_proj: LinearConfig::new(d_m, d_m).with_bias(false).init(device),
            deck_kv_proj: LinearConfig::new(d_m, d_m * 2)
                .with_bias(false)
                .init(device),
            deck_attn_gate: LinearConfig::new(d_m, n_heads)
                .with_bias(false)
                .init(device),
            deck_attn_o: LinearConfig::new(d_m, d_m).with_bias(false).init(device),
            deck_out_proj: LinearConfig::new(4 * d_m, d_out)
                .with_bias(false)
                .init(device),
            deck_matchup_proj: LinearConfig::new(d_out, d_out)
                .with_bias(false)
                .init(device),
            speed_proj: LinearConfig::new(d_out * 2, R0_SPEED_DIM).init(device),
            d_m,
            n_heads,
            head_dim: (d_m / n_heads).max(1),
            bus_channels,
            deck_bus_inv_scale: (MY_DECK_SLOTS as f32).sqrt().recip(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward(
        &self,
        char_id_vec: Tensor<3>,
        char_sem_vec: Tensor<3>,
        deck_opt: Option<(Tensor<3>, Tensor<3>, Tensor<2, Int>, Tensor<3>)>,
        bus_prod_table: &Tensor<2>,
        bus_cons_table: &Tensor<2>,
        w_dtype: FloatDType,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>, Tensor<2>) {
        let (z_char, z_chars_matchup) =
            self.char_compiler
                .forward(char_id_vec, char_sem_vec, pure_f16_infer, split_k);
        let [bsz, d_out] = z_chars_matchup.dims();
        let dev = z_chars_matchup.device();

        let z_deck = if let Some((deck_id_vec, deck_sem_vec, deck_vocab_ids, dp)) = deck_opt {
            let has_deck = dp
                .clone()
                .sum_dim(1)
                .greater_equal_elem(0.5)
                .float()
                .cast(w_dtype)
                .reshape([bsz, 1]); // [B, 1]
            let d_in = Tensor::cat(vec![deck_id_vec, deck_sem_vec], 2);
            let mut d_tok = silu(fast_rms_norm(
                linear_3d(&self.deck_in_proj, d_in, split_k),
                pure_f16_infer,
            )) * dp.clone();

            let max_id = (bus_prod_table.dims()[0].saturating_sub(1)) as i64;
            let flat_ids = deck_vocab_ids
                .clamp(0, max_id)
                .reshape([bsz * MY_DECK_SLOTS]);
            let cast_match = |t: Tensor<3>| -> Tensor<3> {
                if t.dtype() != DType::from(w_dtype) {
                    t.cast(w_dtype)
                } else {
                    t
                }
            };
            let p_mat = cast_match(bus_prod_table.clone().select(0, flat_ids.clone()).reshape([
                bsz,
                MY_DECK_SLOTS,
                self.bus_channels,
            ])) * dp.clone();
            let c_mat = cast_match(bus_cons_table.clone().select(0, flat_ids).reshape([
                bsz,
                MY_DECK_SLOTS,
                self.bus_channels,
            ])) * dp.clone();
            let hd = fast_rms_norm(d_tok.clone(), pure_f16_infer);
            let bus_state = p_mat
                .swap_dims(1, 2)
                .matmul(linear_3d(&self.deck_bus_in, hd.clone(), split_k))
                .mul_scalar(self.deck_bus_inv_scale);
            let gate = sigmoid(linear_3d(&self.deck_bus_gate, hd, split_k));
            let bus_read = (c_mat * gate).matmul(bus_state);
            d_tok = (d_tok + linear_3d(&self.deck_bus_out, bus_read, split_k)) * dp.clone();

            let q_seed = self
                .deck_queries
                .val()
                .unsqueeze_dim::<3>(0)
                .expand([bsz, 4, self.d_m]);
            let hq = fast_rms_norm(q_seed, pure_f16_infer);
            let q = fast_rms_norm_swap12(
                linear_3d(&self.deck_q_proj, hq.clone(), split_k).reshape([
                    bsz,
                    4,
                    self.n_heads,
                    self.head_dim,
                ]),
                pure_f16_infer,
            );
            let mut kv_parts = linear_3d(
                &self.deck_kv_proj,
                fast_rms_norm(d_tok, pure_f16_infer),
                split_k,
            )
            .chunk(2, 2);
            let v_raw = kv_parts.pop().unwrap();
            let k_raw = kv_parts.pop().unwrap();
            let k = fast_rms_norm_swap12(
                k_raw.reshape([bsz, MY_DECK_SLOTS, self.n_heads, self.head_dim]),
                pure_f16_infer,
            );
            let v = v_raw
                .reshape([bsz, MY_DECK_SLOTS, self.n_heads, self.head_dim])
                .swap_dims(1, 2);

            // Empty-deck NaN guard matching `model_v9.py:443-448`:
            // keep slot 0 unmasked when all 30 deck slots are 0, then zero `z_deck` via `has_deck`.
            let valid_1d = dp.reshape([bsz, MY_DECK_SLOTS]).greater_equal_elem(0.5); // [B, 30]
            let no_cards = valid_1d.clone().any_dim(1).bool_not(); // [B, 1]
            let mut slot0_arr = [false; MY_DECK_SLOTS];
            slot0_arr[0] = true;
            let slot0_t = Tensor::<1, Bool>::from_data(slot0_arr.as_slice(), &dev)
                .reshape([1, MY_DECK_SLOTS]);
            let safe_valid = valid_1d.bool_or(
                no_cards
                    .expand([bsz, MY_DECK_SLOTS])
                    .bool_and(slot0_t.expand([bsz, MY_DECK_SLOTS])),
            );
            let deck_mask = safe_valid
                .bool_not()
                .reshape([bsz, 1, 1, MY_DECK_SLOTS])
                .expand([bsz, self.n_heads, 4, MY_DECK_SLOTS]);

            let attn_out = burn_attention(
                q,
                k,
                v,
                Some(deck_mask),
                None,
                AttentionModuleOptions::default(),
            )
            .swap_dims(1, 2);
            let a_gate =
                sigmoid(linear_3d(&self.deck_attn_gate, hq, split_k)).unsqueeze_dim::<4>(3);
            let pooled = linear_3d(
                &self.deck_attn_o,
                (attn_out * a_gate).reshape([bsz, 4, self.d_m]),
                split_k,
            )
            .reshape([bsz, 4 * self.d_m]);
            linear_2d(&self.deck_out_proj, pooled, split_k) * has_deck
        } else {
            Tensor::<2>::zeros([bsz, d_out], &dev).cast(w_dtype)
        };

        let z_matchup =
            z_chars_matchup + linear_2d(&self.deck_matchup_proj, z_deck.clone(), split_k);
        let z_speed = silu(linear_2d(
            &self.speed_proj,
            Tensor::cat(vec![z_matchup.clone(), z_deck.clone()], 1),
            split_k,
        ));
        (z_char, z_matchup, z_deck, z_speed)
    }
}

#[derive(Module, Debug)]
struct HybridBlockV9 {
    cross_q: Option<Linear>,
    cross_gate: Option<Linear>,
    cross_o: Option<Linear>,
    qkv: Option<Linear>,
    self_gate: Option<Linear>,
    o_proj: Option<Linear>,
    gate_up: Option<Linear>,
    down: Option<Linear>,
    relu_fc1: Option<Linear>,
    relu_fc2: Option<Linear>,
    n_heads: usize,
    head_dim: usize,
}

impl HybridBlockV9 {
    fn new(
        d: usize,
        n_heads: usize,
        use_relu_sq: bool,
        ffn_mult: usize,
        has_cross: bool,
        has_self: bool,
        device: &Device,
    ) -> Self {
        let n_heads = n_heads.max(1);
        let head_dim = (d / n_heads).max(1);
        let d_ff = if use_relu_sq {
            d * ffn_mult.max(1)
        } else {
            d * 2
        };
        let (cross_q, cross_gate, cross_o) = if has_cross {
            (
                Some(LinearConfig::new(d, d).with_bias(false).init(device)),
                Some(LinearConfig::new(d, n_heads).with_bias(false).init(device)),
                Some(LinearConfig::new(d, d).with_bias(false).init(device)),
            )
        } else {
            (None, None, None)
        };
        let (qkv, self_gate, o_proj) = if has_self {
            (
                Some(LinearConfig::new(d, d * 3).with_bias(false).init(device)),
                Some(LinearConfig::new(d, n_heads).with_bias(false).init(device)),
                Some(LinearConfig::new(d, d).with_bias(false).init(device)),
            )
        } else {
            (None, None, None)
        };
        let (gate_up, down, relu_fc1, relu_fc2) = if use_relu_sq {
            (
                None,
                None,
                Some(LinearConfig::new(d, d_ff).with_bias(false).init(device)),
                Some(LinearConfig::new(d_ff, d).with_bias(false).init(device)),
            )
        } else {
            (
                Some(LinearConfig::new(d, d_ff * 2).with_bias(false).init(device)),
                Some(LinearConfig::new(d_ff, d).with_bias(false).init(device)),
                None,
                None,
            )
        };
        Self {
            cross_q,
            cross_gate,
            cross_o,
            qkv,
            self_gate,
            o_proj,
            gate_up,
            down,
            relu_fc1,
            relu_fc2,
            n_heads,
            head_dim,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward(
        &self,
        mut x: Tensor<3>,
        k_ctx: &Tensor<4>,
        v_ctx: &Tensor<4>,
        ctx_mask_bool: &Tensor<4, Bool>,
        pure_f16_infer: bool,
        split_k: SplitKMode,
        return_kv: bool,
        ffn_mod: Option<&Tensor<2>>,
    ) -> (Tensor<3>, Option<(Tensor<4>, Tensor<4>)>) {
        let [bsz, seq, d] = x.dims();
        if let (Some(cross_q), Some(cross_gate), Some(cross_o)) =
            (&self.cross_q, &self.cross_gate, &self.cross_o)
        {
            let h_c = fast_rms_norm(x.clone(), pure_f16_infer);
            let q_c = fast_rms_norm_swap12(
                linear_3d(cross_q, h_c.clone(), split_k).reshape([
                    bsz,
                    seq,
                    self.n_heads,
                    self.head_dim,
                ]),
                pure_f16_infer,
            );
            let c_mask = ctx_mask_bool
                .clone()
                .expand([bsz, self.n_heads, seq, CONTEXT_TOKENS]);
            let cross_out = burn_attention(
                q_c,
                k_ctx.clone(),
                v_ctx.clone(),
                Some(c_mask),
                None,
                AttentionModuleOptions::default(),
            )
            .swap_dims(1, 2);
            let c_gate = sigmoid(linear_3d(cross_gate, h_c, split_k)).unsqueeze_dim::<4>(3);
            x = x + linear_3d(
                cross_o,
                (cross_out * c_gate).reshape([bsz, seq, d]),
                split_k,
            );
        }

        let kv_out = if let (Some(qkv), Some(self_gate), Some(o_proj)) =
            (&self.qkv, &self.self_gate, &self.o_proj)
        {
            let h_s = fast_rms_norm(x.clone(), pure_f16_infer);
            let mut parts = linear_3d(qkv, h_s.clone(), split_k).chunk(3, 2);
            let v_raw = parts.pop().unwrap();
            let k_raw = parts.pop().unwrap();
            let q_raw = parts.pop().unwrap();
            let v = v_raw
                .reshape([bsz, seq, self.n_heads, self.head_dim])
                .swap_dims(1, 2);
            let k = fast_rms_norm_swap12(
                k_raw.reshape([bsz, seq, self.n_heads, self.head_dim]),
                pure_f16_infer,
            );
            let q = fast_rms_norm_swap12(
                q_raw.reshape([bsz, seq, self.n_heads, self.head_dim]),
                pure_f16_infer,
            );
            let kv_saved = return_kv.then(|| (k.clone(), v.clone()));
            let self_out = burn_attention(q, k, v, None, None, AttentionModuleOptions::default())
                .swap_dims(1, 2);
            let s_gate = sigmoid(linear_3d(self_gate, h_s, split_k)).unsqueeze_dim::<4>(3);
            x = x + linear_3d(o_proj, (self_out * s_gate).reshape([bsz, seq, d]), split_k);
            kv_saved
        } else {
            None
        };

        let h_f = fast_rms_norm(x.clone(), pure_f16_infer);
        let mut ff = match (&self.relu_fc1, &self.relu_fc2, &self.gate_up, &self.down) {
            (Some(fc1), Some(fc2), _, _) => {
                let r = relu(linear_3d(fc1, h_f, split_k));
                linear_3d(fc2, r.clone() * r, split_k)
            }
            (_, _, Some(gate_up), Some(down)) => {
                let mut gu = linear_3d(gate_up, h_f, split_k).chunk(2, 2);
                let up = gu.pop().unwrap();
                let gate = gu.pop().unwrap();
                linear_3d(down, silu(gate) * up, split_k)
            }
            _ => unreachable!(),
        };
        if let Some(m) = ffn_mod {
            ff = ff * m.clone().unsqueeze_dim::<3>(1);
        }
        (x + ff, kv_out)
    }
}

/// Pure-Rust Burn 0.22 `RetaimNetV9` (`v9.0-gts-core`) inference model.
#[derive(Module, Debug)]
pub struct RetaimNetV9 {
    dense_to_vocab: Tensor<1, Int>,
    mulligan_bits: Tensor<2>,
    bus_prod: Tensor<2>,
    bus_cons: Tensor<2>,
    bus96_prio_feat: Tensor<2>,
    gts_sem: Embedding,
    id_emb: Embedding,
    equip_slot_emb: Embedding,
    sheaf_equip: SheafEquipRestrictionV9,
    full_bus96: Option<FullBus96Pass>,
    r0_compiler: Option<R0DeckCompiler>,
    global_fc: Linear,
    token_fc: Linear,
    core_pos_emb: Embedding,
    ctx_pos_emb: Embedding,
    cross_kv: Linear,
    adt_mode_router: Option<Linear>,
    adt_mod_fused: Option<Linear>,
    block_attnres: Option<BlockAttnRes>,
    blocks: Vec<HybridBlockV9>,
    ptr_ctx_q: Linear,
    ptr_ctx_gate: Linear,
    ptr_ctx_o: Linear,
    ctx_fc: Linear,
    actor_h3: Vec<ResReLuSqBlock>,
    critic_h3: Vec<ResReLuSqBlock>,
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
    belief_fc1: Linear,
    belief_fc2: Linear,
    belief_static_fc1: Linear,
    belief_static_fc2: Linear,
    critic_fc1: Linear,
    critic_hl: Linear,
    critic_win: Linear,
    aux_eor_hp: Linear,
    aux_eor_ko: Linear,
    aux_char_surv: Linear,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    n_layers: usize,
    use_relu_sq: bool,
    ffn_mult: usize,
    actor_h3_blocks: usize,
    critic_h3_blocks: usize,
    use_gts_ir_net: bool,
    use_block_attnres: bool,
    attnres_groups: usize,
    use_full_bus96: bool,
    use_r0_deck_compiler: bool,
    use_adt_modes: bool,
    bus_channels: usize,
    r0_d_model: usize,
    r0_n_heads: usize,
    r0_n_layers: usize,
    adt_num_modes: usize,
    id_soft_cap_radius: f32,
    ptr_scale: f32,
}

impl RetaimNetV9 {
    /// Load a PyTorch `.safetensors` `RetaimNetV9` checkpoint with fail-closed metadata checks.
    pub fn load_safetensors(
        mut self,
        path: &str,
        target_dtype: FloatDType,
    ) -> Result<Self, String> {
        let p = std::path::Path::new(path);
        let hdr = read_safetensors_header(p)?;
        let meta = safetensors_metadata(&hdr);
        let saved = RetaimNetV9Config::from_safetensors_meta(&meta, path)?;
        let id_emb_baked = parse_meta_bool(&meta, "id_emb_baked", path)?;

        if saved.d_model != self.d_model
            || saved.n_heads != self.n_heads
            || saved.n_layers != self.n_layers
            || saved.use_relu_sq != self.use_relu_sq
            || saved.ffn_mult != self.ffn_mult
            || saved.actor_h3_blocks != self.actor_h3_blocks
            || saved.critic_h3_blocks != self.critic_h3_blocks
            || saved.use_block_attnres != self.use_block_attnres
            || saved.attnres_groups != self.attnres_groups
            || saved.use_full_bus96 != self.use_full_bus96
            || saved.use_r0_deck_compiler != self.use_r0_deck_compiler
            || saved.use_adt_modes != self.use_adt_modes
            || saved.bus_channels != self.bus_channels
            || saved.r0_d_model != self.r0_d_model
            || saved.r0_n_heads != self.r0_n_heads
            || saved.r0_n_layers != self.r0_n_layers
            || saved.adt_num_modes != self.adt_num_modes
            || (saved.id_soft_cap_radius - self.id_soft_cap_radius).abs() > 1e-6
        {
            return Err(format!(
                "safetensors v9 config mismatch in {path}: saved={saved:?}"
            ));
        }

        let adapter = PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::from(target_dtype)));
        let mut store = SafetensorsStore::from_file(p)
            .with_from_adapter(adapter)
            .allow_partial(true);
        let res = self.load_from(&mut store).map_err(|e| format!("{e}"))?;
        if !res.missing.is_empty() {
            return Err(format!(
                "safetensors v9 missing required tensors in {path}: {:?}",
                res.missing
            ));
        }
        if !res.errors.is_empty() {
            return Err(format!(
                "safetensors v9 load errors in {path}: {:?}",
                res.errors
            ));
        }
        for key in &res.unused {
            if !is_v9_train_only_key(key) {
                return Err(format!(
                    "safetensors v9 unexpected unused tensor `{key}` in {path}"
                ));
            }
        }

        // Apply FP32 radial soft-cap on raw FP32 weights BEFORE casting to target_dtype
        // (avoids F16/BF16 overflow -> NaN and double-quantization drift vs PyTorch & Metal).
        if !id_emb_baked && self.id_soft_cap_radius > 0.0 {
            let (shape, mut raw_w) =
                crate::model::read_safetensors_tensor_f32(p, &hdr, "id_emb.weight")?;
            if shape.len() != 2 {
                return Err(format!(
                    "safetensors v9 id_emb.weight expected 2D shape in {path}, got {shape:?}"
                ));
            }
            let (rows, cols) = (shape[0], shape[1]);
            radial_soft_cap_f32_inplace(&mut raw_w, rows, cols, self.id_soft_cap_radius);
            let device = self.id_emb.weight.device();
            let capped = Tensor::<2>::from_data(TensorData::new(raw_w, [rows, cols]), &device)
                .cast(target_dtype);
            self.id_emb.weight = Param::from_tensor(capped);
        }

        if target_dtype != FloatDType::F32 {
            self.cast_infer_buffers(target_dtype);
        }
        Ok(self)
    }

    #[inline]
    fn cast_infer_buffers(&mut self, dtype: FloatDType) {
        if self.mulligan_bits.dtype() != DType::from(dtype) {
            self.mulligan_bits = self.mulligan_bits.clone().cast(dtype);
        }
        if self.bus96_prio_feat.dtype() != DType::from(dtype) {
            self.bus96_prio_feat = self.bus96_prio_feat.clone().cast(dtype);
        }
        if self.use_full_bus96 || self.use_r0_deck_compiler {
            if self.bus_prod.dtype() != DType::from(dtype) {
                self.bus_prod = self.bus_prod.clone().cast(dtype);
            }
            if self.bus_cons.dtype() != DType::from(dtype) {
                self.bus_cons = self.bus_cons.clone().cast(dtype);
            }
        }
    }

    pub fn cast_float_dtype(mut self, dtype: FloatDType) -> Self {
        struct CastMapper(FloatDType);
        impl ModuleMapper for CastMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|t| t.cast(self.0))
            }
        }
        self.cast_infer_buffers(dtype);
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

    #[inline]
    fn remap_dense_ids(&self, dense_ids: Tensor<2, Int>) -> Tensor<2, Int> {
        let [bsz, seq] = dense_ids.dims();
        let max_dense = (self.dense_to_vocab.dims()[0].saturating_sub(1)) as i64;
        let flat = dense_ids.clamp(0, max_dense).reshape([bsz * seq]);
        self.dense_to_vocab
            .clone()
            .select(0, flat)
            .reshape([bsz, seq])
    }

    #[inline]
    fn lookup_sem(&self, vocab_ids: Tensor<2, Int>, out_dtype: FloatDType) -> Tensor<3> {
        let max_id = (self.gts_sem.weight.dims()[0].saturating_sub(1)) as i64;
        let ids = if max_id < (VOCAB_SIZE - 1) as i64 {
            vocab_ids.clamp(0, max_id)
        } else {
            vocab_ids
        };
        let sem = self.gts_sem.forward(ids);
        if sem.dtype() != DType::from(out_dtype) {
            sem.cast(out_dtype)
        } else {
            sem
        }
    }

    #[inline]
    fn embed_ids(&self, ids: Tensor<2, Int>, out_dtype: FloatDType) -> Tensor<3> {
        let max_id = (self.id_emb.weight.dims()[0].saturating_sub(1)) as i64;
        let ids = if max_id < (VOCAB_SIZE - 1) as i64 {
            ids.clamp(0, max_id)
        } else {
            ids
        };
        let emb = self.id_emb.forward(ids);
        if emb.dtype() != DType::from(out_dtype) {
            emb.cast(out_dtype)
        } else {
            emb
        }
    }

    #[allow(clippy::type_complexity)]
    fn encode_backbone(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        need_policy_tensors: bool,
    ) -> (
        Tensor<2>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
        Option<Tensor<2>>,
        Tensor<2>,
        Tensor<2, Int>,
    ) {
        let w_dtype = self.weight_float_dtype();
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);

        let actor_obs = if actor_obs.dtype() != DType::from(w_dtype) {
            actor_obs.cast(w_dtype)
        } else {
            actor_obs
        };
        let [bsz, _] = actor_obs.dims();
        let dev = actor_obs.device();

        let g_feat = actor_obs.clone().slice([0..bsz, 0..GLOBAL_FEAT_DIM]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                GLOBAL_FEAT_DIM..(GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        let core_live = t_feat
            .clone()
            .slice([0..bsz, 0..REGISTER_TOK_IDX, 0..1])
            .greater_equal_elem(0.5)
            .float()
            .cast(w_dtype);
        let all_present = t_feat
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..1])
            .greater_equal_elem(0.5)
            .float()
            .cast(w_dtype);
        let ctx_present = t_feat
            .clone()
            .slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..1]);
        let ctx_mask_bool = ctx_present
            .lower_elem(0.5)
            .reshape([bsz, 1, 1, CONTEXT_TOKENS]);
        let hand_bank_oh = need_policy_tensors.then(|| {
            t_feat.clone().slice([
                0..bsz,
                MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
                HAND_BANK_FEAT_START..HAND_BANK_FEAT_END,
            ])
        });

        let g_proj = silu(fast_rms_norm(
            linear_2d(&self.global_fc, g_feat, split_k),
            pure_f16_infer,
        ));
        let d = g_proj.dims()[1];

        let eq_present_4d = char_equip_ids
            .clone()
            .greater_equal_elem(1)
            .float()
            .cast(w_dtype)
            .reshape([bsz, TOTAL_CHARS_LEN, 4, 1]);

        let ids_all = Tensor::cat(vec![token_ids, char_equip_ids], 1); // [B, 120]
        let mapped_all = self.remap_dense_ids(ids_all);
        let char_vocab_ids = mapped_all.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN]);
        let tok_vocab_ids = mapped_all.clone().slice([0..bsz, 0..NUM_ENTITY_TOKENS]);

        let emb_all = self.embed_ids(mapped_all.clone(), w_dtype);
        let sem_all = self.lookup_sem(mapped_all, w_dtype);
        let id_vec = emb_all
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..EMB_DIM]);
        let sem_vec = sem_all
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..STATIC_SEM_DIM]);
        let eq_vec_4d = emb_all
            .slice([
                0..bsz,
                NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                0..EMB_DIM,
            ])
            .reshape([bsz, TOTAL_CHARS_LEN, 4, EMB_DIM]);
        let eq_sem_4d = sem_all
            .slice([
                0..bsz,
                NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                0..STATIC_SEM_DIM,
            ])
            .reshape([bsz, TOTAL_CHARS_LEN, 4, STATIC_SEM_DIM]);

        let t_in = Tensor::cat(vec![t_feat, id_vec.clone(), sem_vec.clone()], 2);
        let e_tok_raw = silu(fast_rms_norm(
            linear_3d(&self.token_fc, t_in, split_k),
            pure_f16_infer,
        ));

        let slot_vec = self.equip_slot_emb.weight.val().reshape([1, 1, 4, EMB_DIM]);
        let eq_in = Tensor::cat(vec![eq_vec_4d + slot_vec, eq_sem_4d], 3);
        let chars_fused = self.sheaf_equip.forward(
            e_tok_raw.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]),
            eq_in,
            eq_present_4d,
            split_k,
        );

        let mut core = Tensor::cat(
            vec![
                chars_fused,
                e_tok_raw
                    .clone()
                    .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS, 0..d]),
            ],
            1,
        ) + self.core_pos_emb.weight.val().unsqueeze_dim::<3>(0)
            + g_proj.clone().unsqueeze_dim::<3>(1);

        let ctx_tok = e_tok_raw.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..d])
            + self.ctx_pos_emb.weight.val().unsqueeze_dim::<3>(0);

        let (z_matchup, z_speed) = if let Some(ref r0) = self.r0_compiler {
            let deck_opt = my_deck_ids.map(|md| {
                let deck_v = self.remap_dense_ids(md);
                let d_id = self.embed_ids(deck_v.clone(), w_dtype);
                let d_sem = self.lookup_sem(deck_v.clone(), w_dtype);
                let d_pres = deck_v
                    .clone()
                    .greater_equal_elem(1)
                    .float()
                    .cast(w_dtype)
                    .unsqueeze_dim::<3>(2);
                (d_id, d_sem, deck_v, d_pres)
            });
            let (z_char, z_m, z_deck, z_s) = r0.forward(
                id_vec.slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..EMB_DIM]),
                sem_vec.slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..STATIC_SEM_DIM]),
                deck_opt,
                &self.bus_prod,
                &self.bus_cons,
                w_dtype,
                pure_f16_infer,
                split_k,
            );
            core = Tensor::cat(
                vec![
                    core.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]) + z_char,
                    core.clone()
                        .slice([0..bsz, TOTAL_CHARS_LEN..MY_DECK_TOK_IDX, 0..d]),
                    core.clone()
                        .slice([0..bsz, MY_DECK_TOK_IDX..(MY_DECK_TOK_IDX + 1), 0..d])
                        + z_deck.unsqueeze_dim::<3>(1),
                    core.slice([0..bsz, REGISTER_TOK_IDX..(REGISTER_TOK_IDX + 1), 0..d])
                        + z_m.clone().unsqueeze_dim::<3>(1),
                ],
                1,
            );
            (z_m, z_s)
        } else {
            (
                Tensor::<2>::zeros([bsz, d], &dev).cast(w_dtype),
                Tensor::<2>::zeros([bsz, R0_SPEED_DIM], &dev).cast(w_dtype),
            )
        };

        if let Some(ref bus96) = self.full_bus96 {
            core = bus96.forward(
                core,
                ctx_tok.clone(),
                tok_vocab_ids,
                all_present,
                &self.bus_prod,
                &self.bus_cons,
                &self.bus96_prio_feat,
                w_dtype,
                pure_f16_infer,
                split_k,
            );
        }

        let (mode_probs, ffn_mods) =
            if let (Some(router), Some(mod_fused)) = (&self.adt_mode_router, &self.adt_mod_fused) {
                let cls_norm = fast_rms_norm(
                    core.clone()
                        .slice([0..bsz, GLOBAL_CLS_TOK_IDX..(GLOBAL_CLS_TOK_IDX + 1), 0..d])
                        .reshape([bsz, d]),
                    pure_f16_infer,
                );
                let adt_in = Tensor::cat(vec![cls_norm, z_speed], 1);
                let mp = softmax(cast_f32(linear_2d(router, adt_in, split_k)), 1);
                let mp_w = if mp.dtype() != DType::from(w_dtype) {
                    mp.clone().cast(w_dtype)
                } else {
                    mp.clone()
                };
                let mods = tanh(linear_2d(mod_fused, mp_w, split_k))
                    .mul_scalar(0.5)
                    .add_scalar(1.0)
                    .reshape([bsz, self.n_layers, d]);
                (Some(mp), Some(mods))
            } else {
                (None, None)
            };

        let mut kv_ctx = linear_3d(
            &self.cross_kv,
            fast_rms_norm(ctx_tok.clone(), pure_f16_infer),
            split_k,
        )
        .chunk(2, 2);
        let vc_raw = kv_ctx.pop().unwrap();
        let kc_raw = kv_ctx.pop().unwrap();
        let k_ctx = fast_rms_norm_swap12(
            kc_raw.reshape([bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim]),
            pure_f16_infer,
        );
        let v_ctx = vc_raw
            .reshape([bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let n_blocks = self.blocks.len();
        let mut last_self_kv: Option<(Tensor<4>, Tensor<4>)> = None;

        if let Some(ref ar) = self.block_attnres {
            let mut completed: Vec<Tensor<3>> = vec![core.clone()];
            let mut cur: Option<Tensor<3>> = None;
            let dq = ar.depth_queries.val();
            for (i, blk) in self.blocks.iter().enumerate() {
                let h_in = if i == 0 {
                    core.clone()
                } else {
                    if i % ar.group_size == 0
                        && let Some(prev) = cur.take()
                    {
                        completed.push(prev);
                    }
                    let mut sources = completed.clone();
                    if let Some(ref c) = cur {
                        sources.push(c.clone());
                    }
                    let qi = dq.clone().slice([(i - 1)..i, 0..d]).reshape([d]);
                    BlockAttnRes::aggregate(&sources, qi, w_dtype)
                };
                let fm = ffn_mods.as_ref().map(|mods| {
                    mods.clone()
                        .slice([0..bsz, i..(i + 1), 0..d])
                        .reshape([bsz, d])
                });
                let (h_out, kv_opt) = blk.forward(
                    h_in,
                    &k_ctx,
                    &v_ctx,
                    &ctx_mask_bool,
                    pure_f16_infer,
                    split_k,
                    need_policy_tensors && i + 1 == n_blocks,
                    fm.as_ref(),
                );
                cur = Some(h_out);
                if kv_opt.is_some() {
                    last_self_kv = kv_opt;
                }
            }
            if let Some(prev) = cur {
                completed.push(prev);
            }
            core = BlockAttnRes::aggregate(&completed, ar.out_query.val(), w_dtype);
        } else {
            for (i, blk) in self.blocks.iter().enumerate() {
                let fm = ffn_mods.as_ref().map(|mods| {
                    mods.clone()
                        .slice([0..bsz, i..(i + 1), 0..d])
                        .reshape([bsz, d])
                });
                let (h_out, kv_opt) = blk.forward(
                    core,
                    &k_ctx,
                    &v_ctx,
                    &ctx_mask_bool,
                    pure_f16_infer,
                    split_k,
                    need_policy_tensors && i + 1 == n_blocks,
                    fm.as_ref(),
                );
                core = h_out;
                if kv_opt.is_some() {
                    last_self_kv = kv_opt;
                }
            }
        }

        let ptr_ctx = need_policy_tensors.then(|| {
            let (k_last, v_last) = last_self_kv.expect("last v9 block must have self-attention");
            let ptr_ctx_raw = ctx_tok.slice([0..bsz, 0..PTR_CTX_LEN, 0..d]);
            let h_p = fast_rms_norm(ptr_ctx_raw.clone(), pure_f16_infer);
            let q_p = fast_rms_norm_swap12(
                linear_3d(&self.ptr_ctx_q, h_p.clone(), split_k).reshape([
                    bsz,
                    PTR_CTX_LEN,
                    self.n_heads,
                    self.head_dim,
                ]),
                pure_f16_infer,
            );
            let p_out = burn_attention(
                q_p,
                k_last,
                v_last,
                None,
                None,
                AttentionModuleOptions::default(),
            )
            .swap_dims(1, 2);
            let p_gate = sigmoid(linear_3d(&self.ptr_ctx_gate, h_p, split_k)).unsqueeze_dim::<4>(3);
            ptr_ctx_raw
                + linear_3d(
                    &self.ptr_ctx_o,
                    (p_out * p_gate).reshape([bsz, PTR_CTX_LEN, d]),
                    split_k,
                )
        });

        let cls_tok = core
            .clone()
            .slice([0..bsz, GLOBAL_CLS_TOK_IDX..(GLOBAL_CLS_TOK_IDX + 1), 0..d])
            .reshape([bsz, d]);
        let core_mean = masked_live_core_mean(
            core.clone().slice([0..bsz, 0..REGISTER_TOK_IDX, 0..d]),
            core_live,
        );
        let ctx = silu(fast_rms_norm(
            linear_2d(
                &self.ctx_fc,
                Tensor::cat(vec![cls_tok, core_mean, g_proj], 1),
                split_k,
            ),
            pure_f16_infer,
        ));

        if need_policy_tensors {
            (
                ctx,
                Some(core),
                ptr_ctx,
                hand_bank_oh,
                mode_probs,
                z_matchup,
                char_vocab_ids,
            )
        } else {
            (ctx, None, None, None, mode_probs, z_matchup, char_vocab_ids)
        }
    }

    #[inline]
    fn apply_actor_h3(
        &self,
        mut ctx: Tensor<2>,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> Tensor<2> {
        for blk in &self.actor_h3 {
            ctx = blk.forward(ctx, split_k, pure_f16_infer);
        }
        ctx
    }

    #[inline]
    fn oracle_critic_hidden(
        &self,
        ctx: Tensor<2>,
        priv_vec: Tensor<2>,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> Tensor<2> {
        let pv = if priv_vec.dtype() != ctx.dtype() {
            priv_vec.cast(match ctx.dtype() {
                DType::F16 => FloatDType::F16,
                DType::BF16 => FloatDType::BF16,
                _ => FloatDType::F32,
            })
        } else {
            priv_vec
        };
        let mut v_h = silu(fast_rms_norm(
            linear_2d(&self.critic_fc1, Tensor::cat(vec![ctx, pv], 1), split_k),
            pure_f16_infer,
        ));
        for blk in &self.critic_h3 {
            v_h = blk.forward(v_h, split_k, pure_f16_infer);
        }
        v_h
    }

    #[inline]
    fn pwin_logit(
        &self,
        ctx_h3: Tensor<2>,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> Tensor<1> {
        let h = silu(fast_rms_norm(
            linear_2d(&self.pwin_fc1, ctx_h3, split_k),
            pure_f16_infer,
        ));
        cast_f32(linear_2d(&self.pwin_fc2, h, split_k)).squeeze_dim::<1>(1)
    }

    #[inline]
    fn belief(&self, ctx_h3: Tensor<2>, pure_f16_infer: bool, split_k: SplitKMode) -> Tensor<2> {
        let h = silu(fast_rms_norm(
            linear_2d(&self.belief_fc1, ctx_h3, split_k),
            pure_f16_infer,
        ));
        cast_f32(linear_2d(&self.belief_fc2, h, split_k))
    }

    #[inline]
    fn compute_belief_static(
        &self,
        char_vocab_ids: Tensor<2, Int>,
        z_matchup: Tensor<2>,
        w_dtype: FloatDType,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> Tensor<2> {
        let static_in = if self.r0_compiler.is_some() {
            z_matchup
        } else {
            let [bsz, _] = char_vocab_ids.dims();
            let id_c = self.embed_ids(char_vocab_ids.clone(), w_dtype);
            let sem_c = self.lookup_sem(char_vocab_ids, w_dtype);
            let c_cat = Tensor::cat(vec![id_c, sem_c], 2);
            let my_m = c_cat
                .clone()
                .slice([0..bsz, 0..MY_CHARS_LEN, 0..CHAR_EQUIP_IN_DIM])
                .mean_dim(1)
                .reshape([bsz, CHAR_EQUIP_IN_DIM]);
            let opp_m = c_cat
                .slice([0..bsz, MY_CHARS_LEN..TOTAL_CHARS_LEN, 0..CHAR_EQUIP_IN_DIM])
                .mean_dim(1)
                .reshape([bsz, CHAR_EQUIP_IN_DIM]);
            Tensor::cat(vec![my_m, opp_m], 1)
        };
        let h = silu(fast_rms_norm(
            linear_2d(&self.belief_static_fc1, static_in, split_k),
            pure_f16_infer,
        ));
        cast_f32(linear_2d(&self.belief_static_fc2, h, split_k))
    }

    fn policy_from_backbone(
        &self,
        ctx_h3: Tensor<2>,
        core_out: Tensor<3>,
        ptr_ctx: Tensor<3>,
        hand_bank_oh: Tensor<3>,
        action_mask: Tensor<2>,
        split_k: SplitKMode,
    ) -> Tensor<2> {
        let [bsz, _, d] = core_out.dims();
        let w_dtype = self.weight_float_dtype();

        let my_chars = core_out.clone().slice([
            0..bsz,
            MY_CHARS_TOK_START..(MY_CHARS_TOK_START + MY_CHARS_LEN),
            0..d,
        ]);
        let opp_chars = core_out.clone().slice([
            0..bsz,
            OPP_CHARS_TOK_START..(OPP_CHARS_TOK_START + OPP_CHARS_LEN),
            0..d,
        ]);
        let my_hands = core_out.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            0..d,
        ]);
        let active_skills = core_out.clone().slice([
            0..bsz,
            ACTIVE_SKILLS_TOK_START..(ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN),
            0..d,
        ]);
        let my_supports = core_out.clone().slice([
            0..bsz,
            MY_SUPPORTS_TOK_START..(MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN),
            0..d,
        ]);
        let opp_summons = core_out.slice([
            0..bsz,
            OPP_SUMMONS_TOK_START..(OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN),
            0..d,
        ]);
        let select_cands = ptr_ctx.clone().slice([
            0..bsz,
            SELECT_CANDS_CTX_START..(SELECT_CANDS_CTX_START + SELECT_CANDS_LEN),
            0..d,
        ]);
        let my_summons = ptr_ctx.slice([
            0..bsz,
            MY_SUMMONS_CTX_START..(MY_SUMMONS_CTX_START + MY_SUMMONS_LEN),
            0..d,
        ]);

        let sw_logits = cast_f32(linear_3d(&self.ptr_switch, my_chars.clone(), split_k))
            .reshape([bsz, MY_CHARS_LEN]);
        let skill_all = cast_f32(linear_3d(&self.ptr_skill, active_skills, split_k))
            .reshape([bsz, ACTIVE_SKILLS_ALL_LEN]);
        let skill_logits = skill_all.clone().slice([0..bsz, 0..INNATE_SKILLS_LEN]);
        let tech_logit = skill_all.slice([0..bsz, INNATE_SKILLS_LEN..ACTIVE_SKILLS_ALL_LEN]);

        let hand_scalars = linear_3d(&self.ptr_hand_scalars, my_hands.clone(), split_k);
        let play_notarget = hand_scalars.clone().slice([0..bsz, 0..MY_HANDS_LEN, 0..1]);
        let tune_logits = cast_f32(hand_scalars.slice([0..bsz, 0..MY_HANDS_LEN, 1..2]))
            .reshape([bsz, MY_HANDS_LEN]);

        let q_card = linear_3d(&self.ptr_card_q, my_hands.clone(), split_k);
        let target_scores = fused_5bank_pointer_scores(
            q_card,
            [
                linear_3d(&self.ptr_my_char_k, my_chars, split_k),
                linear_3d(&self.ptr_opp_char_k, opp_chars, split_k),
                linear_3d(&self.ptr_my_supp_k, my_supports, split_k),
                linear_3d(&self.ptr_my_summ_k, my_summons, split_k),
                linear_3d(&self.ptr_opp_summ_k, opp_summons, split_k),
            ],
            hand_bank_oh,
            self.ptr_scale,
            w_dtype,
        );
        let play_logits = cast_f32(
            Tensor::cat(vec![play_notarget, target_scores], 2)
                .reshape([bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD]),
        );

        let head_meta = cast_f32(linear_2d(&self.head_meta, ctx_h3.clone(), split_k));
        let declare_end_logit = head_meta.clone().slice([0..bsz, 0..1]);
        let mull_w = linear_3d(
            &self.ptr_mulligan,
            my_hands.slice([0..bsz, 0..MULLIGAN_HAND_LEN, 0..d]),
            split_k,
        )
        .reshape([bsz, MULLIGAN_HAND_LEN]);
        let mb = if self.mulligan_bits.dtype() != mull_w.dtype() {
            self.mulligan_bits.clone().cast(w_dtype)
        } else {
            self.mulligan_bits.clone()
        };
        let mulligan_logits = cast_f32(mull_w.matmul(mb)) + head_meta.clone().slice([0..bsz, 1..2]);
        let reroll_logits = head_meta.clone().slice([0..bsz, 2..18]);
        let sel_q = linear_2d(&self.ptr_select_q, ctx_h3, split_k).unsqueeze_dim::<3>(1);
        let sel_k = linear_3d(&self.ptr_select_k, select_cands, split_k);
        let select_logits = cast_f32(
            sel_q
                .matmul(sel_k.swap_dims(1, 2))
                .mul_scalar(self.ptr_scale)
                .reshape([bsz, SELECT_CANDS_LEN]),
        ) + head_meta.slice([0..bsz, 18..23]);

        let logits = Tensor::cat(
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
        );
        log_softmax(
            logits + cast_f32(action_mask).sub_scalar(1.0).mul_scalar(1e9),
            1,
        )
    }

    pub fn forward_search_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let pure_f16_infer = self.id_emb.weight.val().dtype() == DType::F16;
        let pure_lowp_infer = matches!(self.id_emb.weight.val().dtype(), DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let (ctx, core_opt, ptr_ctx_opt, hb_opt, _, _, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, my_deck_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx, pure_f16_infer, split_k);
        let lp = self.policy_from_backbone(
            ctx_h3.clone(),
            core_opt.unwrap(),
            ptr_ctx_opt.unwrap(),
            hb_opt.unwrap(),
            action_mask,
            split_k,
        );
        let val = sigmoid(self.pwin_logit(ctx_h3, pure_f16_infer, split_k))
            .mul_scalar(2.0)
            .sub_scalar(1.0);
        (lp, val)
    }

    pub fn forward_search_with_belief_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let pure_f16_infer = self.id_emb.weight.val().dtype() == DType::F16;
        let pure_lowp_infer = matches!(self.id_emb.weight.val().dtype(), DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let (ctx, core_opt, ptr_ctx_opt, hb_opt, _, _, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, my_deck_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx, pure_f16_infer, split_k);
        let lp = self.policy_from_backbone(
            ctx_h3.clone(),
            core_opt.unwrap(),
            ptr_ctx_opt.unwrap(),
            hb_opt.unwrap(),
            action_mask,
            split_k,
        );
        let val = sigmoid(self.pwin_logit(ctx_h3.clone(), pure_f16_infer, split_k))
            .mul_scalar(2.0)
            .sub_scalar(1.0);
        let bel = self.belief(ctx_h3, pure_f16_infer, split_k);
        (lp, val, bel)
    }

    pub fn forward_search_with_oracle_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        let pure_f16_infer = self.id_emb.weight.val().dtype() == DType::F16;
        let pure_lowp_infer = matches!(self.id_emb.weight.val().dtype(), DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let (ctx, core_opt, ptr_ctx_opt, hb_opt, _, _, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, my_deck_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx.clone(), pure_f16_infer, split_k);
        let lp = self.policy_from_backbone(
            ctx_h3.clone(),
            core_opt.unwrap(),
            ptr_ctx_opt.unwrap(),
            hb_opt.unwrap(),
            action_mask,
            split_k,
        );
        let p_win_val = sigmoid(self.pwin_logit(ctx_h3, pure_f16_infer, split_k))
            .mul_scalar(2.0)
            .sub_scalar(1.0);
        let v_h = self.oracle_critic_hidden(ctx, critic_priv, pure_f16_infer, split_k);
        let o_win_val =
            sigmoid(cast_f32(linear_2d(&self.critic_win, v_h, split_k)).squeeze_dim::<1>(1))
                .mul_scalar(2.0)
                .sub_scalar(1.0);
        (lp, p_win_val, o_win_val)
    }

    pub fn forward_all_v9(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (ForwardAllOut, Option<Tensor<2>>, Tensor<2>, Tensor<2>) {
        let w_dtype = self.weight_float_dtype();
        let pure_f16_infer = self.id_emb.weight.val().dtype() == DType::F16;
        let pure_lowp_infer = matches!(self.id_emb.weight.val().dtype(), DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let (ctx, core_opt, ptr_ctx_opt, hb_opt, mode_probs, z_matchup, char_vocab_ids) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, my_deck_ids, true);
        let core_out = core_opt.unwrap();
        let [bsz, _, d] = core_out.dims();
        let ctx_h3 = self.apply_actor_h3(ctx.clone(), pure_f16_infer, split_k);
        let log_probs = self.policy_from_backbone(
            ctx_h3.clone(),
            core_out.clone(),
            ptr_ctx_opt.unwrap(),
            hb_opt.unwrap(),
            action_mask,
            split_k,
        );
        let v_h = self.oracle_critic_hidden(ctx.clone(), critic_priv, pure_f16_infer, split_k);
        let v_oracle_logits = cast_f32(linear_2d(&self.critic_hl, v_h.clone(), split_k));
        let oracle_win_logit =
            cast_f32(linear_2d(&self.critic_win, v_h, split_k)).squeeze_dim::<1>(1);
        let p_win_logit = self.pwin_logit(ctx_h3.clone(), pure_f16_infer, split_k);
        let belief_pred = self.belief(ctx_h3, pure_f16_infer, split_k);
        let belief_static =
            self.compute_belief_static(char_vocab_ids, z_matchup, w_dtype, pure_f16_infer, split_k);
        let log_bf = belief_pred.clone() - belief_static.clone();

        let aux_eor_hp =
            cast_f32(linear_2d(&self.aux_eor_hp, ctx.clone(), split_k)).squeeze_dim::<1>(1);
        let aux_eor_ko = cast_f32(linear_2d(&self.aux_eor_ko, ctx, split_k));
        let aux_char_surv = cast_f32(linear_3d(
            &self.aux_char_surv,
            core_out.slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]),
            split_k,
        ))
        .reshape([bsz, TOTAL_CHARS_LEN]);

        (
            ForwardAllOut {
                log_probs,
                v_oracle_logits,
                oracle_win_logit,
                p_win_logit,
                belief_pred,
                aux_eor_hp,
                aux_eor_ko,
                aux_char_surv,
            },
            mode_probs,
            belief_static,
            log_bf,
        )
    }
}

impl BurnSearchModel for RetaimNetV9 {
    #[inline]
    fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        self.forward_search_deck(actor_obs, token_ids, char_equip_ids, None, action_mask)
    }

    #[inline]
    fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        self.forward_search_with_belief_deck(
            actor_obs,
            token_ids,
            char_equip_ids,
            None,
            action_mask,
        )
    }

    #[inline]
    fn forward_search_with_oracle(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        self.forward_search_with_oracle_deck(
            actor_obs,
            token_ids,
            char_equip_ids,
            None,
            critic_priv,
            action_mask,
        )
    }

    #[inline]
    fn forward_search_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        RetaimNetV9::forward_search_deck(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            action_mask,
        )
    }

    #[inline]
    fn forward_search_with_belief_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        RetaimNetV9::forward_search_with_belief_deck(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            action_mask,
        )
    }

    #[inline]
    fn forward_search_with_oracle_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        my_deck_ids: Option<Tensor<2, Int>>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        RetaimNetV9::forward_search_with_oracle_deck(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
            my_deck_ids,
            critic_priv,
            action_mask,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::action::ACTION_SPACE_SIZE;
    use retaim_core::encoder::ACTOR_OBS_DIM;

    fn make_batch(
        device: &Device,
        bsz: usize,
        zero_deck: bool,
    ) -> (
        Tensor<2>,
        Tensor<2, Int>,
        Tensor<2, Int>,
        Tensor<2, Int>,
        Tensor<2>,
        Tensor<2>,
    ) {
        let mut obs = vec![0.0f32; bsz * ACTOR_OBS_DIM];
        let mut tok = vec![0i32; bsz * NUM_ENTITY_TOKENS];
        let eq = vec![0i32; bsz * CHAR_EQUIP_SLOTS];
        let mut md = vec![0i32; bsz * MY_DECK_SLOTS];
        let priv_v = vec![0.0f32; bsz * PRIVILEGED_DIM];
        let mut mask = vec![0.0f32; bsz * ACTION_SPACE_SIZE];
        for b in 0..bsz {
            for t in 0..NUM_ENTITY_TOKENS {
                obs[b * ACTOR_OBS_DIM + GLOBAL_FEAT_DIM + t * TOKEN_FEAT_DIM] =
                    if t < 29 { 1.0 } else { 0.0 };
                tok[b * NUM_ENTITY_TOKENS + t] = if t < 6 { (t + 1) as i32 } else { 0 };
            }
            if !zero_deck {
                for s in 0..MY_DECK_SLOTS {
                    md[b * MY_DECK_SLOTS + s] = 200 + s as i32;
                }
            }
            mask[b * ACTION_SPACE_SIZE + 67] = 1.0;
            mask[b * ACTION_SPACE_SIZE] = 1.0;
        }
        (
            Tensor::<1>::from_data(obs.as_slice(), device).reshape([bsz, ACTOR_OBS_DIM]),
            Tensor::<1, Int>::from_data(tok.as_slice(), device).reshape([bsz, NUM_ENTITY_TOKENS]),
            Tensor::<1, Int>::from_data(eq.as_slice(), device).reshape([bsz, CHAR_EQUIP_SLOTS]),
            Tensor::<1, Int>::from_data(md.as_slice(), device).reshape([bsz, MY_DECK_SLOTS]),
            Tensor::<1>::from_data(priv_v.as_slice(), device).reshape([bsz, PRIVILEGED_DIM]),
            Tensor::<1>::from_data(mask.as_slice(), device).reshape([bsz, ACTION_SPACE_SIZE]),
        )
    }

    #[test]
    fn v9_base_deep_and_empty_deck_nan_guard() {
        let dev = Device::default();
        let (obs, tok, eq, md, priv_v, mask) = make_batch(&dev, 2, false);
        let (_, _, _, md_zero, _, _) = make_batch(&dev, 2, true);

        for (layers, attnres) in [(6, false), (8, true)] {
            let cfg = RetaimNetV9Config::new()
                .with_d_model(32)
                .with_n_heads(4)
                .with_n_layers(layers)
                .with_use_block_attnres(attnres)
                .with_attnres_groups(4)
                .with_r0_d_model(32)
                .with_r0_n_heads(4);
            let m = cfg.init(&dev);
            let (out, mp, bs, lbf) = m.forward_all_v9(
                obs.clone(),
                tok.clone(),
                eq.clone(),
                Some(md.clone()),
                priv_v.clone(),
                mask.clone(),
            );
            assert_eq!(out.log_probs.dims(), [2, ACTION_SPACE_SIZE]);
            assert!(mp.is_some());
            assert_eq!(bs.dims(), [2, PRIVILEGED_DIM]);
            assert_eq!(lbf.dims(), [2, PRIVILEGED_DIM]);

            let (lp_z, v_z) = m.forward_search_deck(
                obs.clone(),
                tok.clone(),
                eq.clone(),
                Some(md_zero.clone()),
                mask.clone(),
            );
            let lp_zv: Vec<f32> = lp_z.into_data().try_to_vec().unwrap();
            let v_zv: Vec<f32> = v_z.into_data().try_to_vec().unwrap();
            assert!(lp_zv[0].is_finite() && lp_zv[67].is_finite());
            assert!(v_zv.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn v9_metadata_validation_fails_closed() {
        let mut meta = HashMap::from([
            ("arch".into(), ARCH_V9_NAME.into()),
            ("vocab_hash".into(), format!("{VOCAB_HASH:#018x}")),
            (
                "vocab_prefix_hash".into(),
                format!("{VOCAB_PREFIX_HASH:#018x}"),
            ),
            (
                "vocab_active_len".into(),
                (VOCAB_ACTIVE_LEN + 1).to_string(),
            ),
            (
                "gts_ir_schema_hash".into(),
                format!("{:#018x}", gts_ir_schema_hash()),
            ),
            (
                "schema_hash".into(),
                format!("{:#018x}", retaim_core::generated_schema::SCHEMA_HASH),
            ),
            (
                "threat_bucket_prefix_hash".into(),
                format!("{THREAT_BUCKET_PREFIX_HASH:#018x}"),
            ),
            (
                "gts_bus_prefix_hash".into(),
                format!("{:#018x}", gts_bus_v9_prefix_hash()),
            ),
            ("dims".into(), SAFETENSORS_DIMS_STR.into()),
            ("d_model".into(), "384".into()),
            ("n_heads".into(), "6".into()),
            ("n_layers".into(), "8".into()),
            ("use_relu_sq".into(), "true".into()),
            ("ffn_mult".into(), "2".into()),
            ("actor_h3_blocks".into(), "0".into()),
            ("critic_h3_blocks".into(), "1".into()),
            ("use_gts_ir_net".into(), "true".into()),
            ("use_block_attnres".into(), "true".into()),
            ("attnres_groups".into(), "4".into()),
            ("use_full_bus96".into(), "true".into()),
            ("use_r0_deck_compiler".into(), "true".into()),
            ("use_adt_modes".into(), "true".into()),
            ("bus_channels".into(), "32".into()),
            ("r0_d_model".into(), "192".into()),
            ("r0_n_heads".into(), "4".into()),
            ("r0_n_layers".into(), "2".into()),
            ("adt_num_modes".into(), "4".into()),
            ("id_soft_cap_radius".into(), "1.5".into()),
            ("id_emb_baked".into(), "true".into()),
        ]);
        assert!(RetaimNetV9Config::from_safetensors_meta(&meta, "ok.safetensors").is_ok());

        meta.insert("gts_ir_schema_hash".into(), "0x0000000000000000".into());
        assert!(RetaimNetV9Config::from_safetensors_meta(&meta, "bad.safetensors").is_err());

        for key in [
            "schema_hash",
            "threat_bucket_prefix_hash",
            "gts_bus_prefix_hash",
        ] {
            let mut m = meta.clone();
            m.insert(
                "gts_ir_schema_hash".into(),
                format!("{:#018x}", gts_ir_schema_hash()),
            );
            m.insert(key.into(), "0x0000000000000000".into());
            assert!(
                RetaimNetV9Config::from_safetensors_meta(&m, "bad.safetensors").is_err(),
                "expected failure when {key} mismatches"
            );
        }
    }

    #[test]
    fn radial_soft_cap_f32_prevents_f16_overflow_and_preserves_norm_bound() {
        let mut raw = vec![500.0f32; 4]; // ||w|| = 1000, > f16 max if squared in f16!
        radial_soft_cap_f32_inplace(&mut raw, 1, 4, 1.5);
        assert!(raw.iter().all(|v| v.is_finite()));
        let norm = raw.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!(
            norm < 1.5 && norm > 1.499,
            "capped norm should approach radius=1.5 from below, got {norm}"
        );
    }
}
