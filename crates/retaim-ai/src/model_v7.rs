// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Pure-Rust Burn 0.22 `RetaimNet-v7` (`v7.0-sheaf-evoformer-hypernet-adt`, locked Pareto-optimal
// Tier C winner) inference architecture:
// - Extends `v6` `Alt-A1-Fixed + Qwen Gate + ReLU²/SwiGLU + H3` with the 3 inference-active
//   v7.0 modules (zero custom attention kernels — all attention stays standard QK-Norm SDPA):
//   1. Stack A1 (`GTS-Sheaf-Bus`):
//      - `SheafEquipRestriction`: signed cellular-sheaf restriction `r_{c,e} = tanh(W_r([h_c, h_e]))`
//        masked by `eq_id != 0` replacing flat `char_equip_fc`.
//      - `BusIncidencePass`: single-hop hypergraph incidence pass over Core 32 using SSOT constant
//        buffers `retaim_core::v2::gts_bus::build_gts_bus_tables()` (`[8192, 32]`).
//   2. Stack A2 (`R0-HyperNet`):
//      - 2-layer Transformer (`d_m=192, h=4, L=2`) over the 6 characters' `[id_vec, sem_vec]`
//        injecting `z_char` into `core[:, 0..6]` and `z_matchup` into `core[:, REGISTER_TOK_IDX]`
//        ONLY (deliberately excluding `GLOBAL_CLS_TOK_IDX = 29`).
//   3. Stack A5 (`ADT` Guard-Gated Tactical Mode Control):
//      - Stateless 4-mode router `q_t = softmax(W_mode(rms_norm(core[:, GLOBAL_CLS_TOK_IDX])))`
//        modulating each trunk block's FFN output by `m_l = 1.0 + 0.5 * tanh(q_t @ W_mod_l)`.
// - Stack A6 (`use_structured_heads`) training-only auxiliary heads (`belief_static_fc{1,2}`,
//   `hji_cbf_head`, `pmp_lambda_head`, `v_jump_head`) are validated in metadata and safely skipped
//   during `.safetensors` loading while fail-closed checking every inference-critical tensor.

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
    ACTIVE_SKILLS_TOK_START, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS, DENSE_VOCAB_SIZE,
    GLOBAL_CLS_TOK_IDX, GLOBAL_FEAT_DIM, HAND_BANK_FEAT_END, HAND_BANK_FEAT_START,
    MY_CHARS_TOK_START, MY_HANDS_TOK_START, MY_SUPPORTS_TOK_START, NUM_ENTITY_TOKENS,
    OPP_CHARS_TOK_START, OPP_SUMMONS_TOK_START, PRIVILEGED_DIM, REGISTER_TOK_IDX, STATIC_SEM_DIM,
    TOKEN_FEAT_DIM, VOCAB_SIZE, build_dense_to_vocab_lut, build_static_sem_table,
};
use retaim_core::v2::generated::vocab::VOCAB_HASH;
use retaim_core::v2::gts_bus::{GTS_BUS_DIM, build_gts_bus_tables};
use retaim_env::SAFETENSORS_DIMS_STR;

use crate::model::{
    ACTIVE_SKILLS_ALL_LEN, CHAR_EQUIP_IN_DIM, EMB_DIM, ForwardAllOut, HEAD_META_DIM, HL_NUM_BINS,
    INNATE_SKILLS_LEN, MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN, MY_CHARS_LEN, MY_HANDS_LEN,
    MY_SUMMONS_CTX_START, MY_SUMMONS_LEN, MY_SUPPORTS_LEN, OPP_CHARS_LEN, OPP_SUMMONS_LEN,
    PTR_CTX_LEN, PTR_DIM, ResReLuSqBlock, RetaimNet, SELECT_CANDS_CTX_START, SELECT_CANDS_LEN,
    SplitKMode, TOKEN_IN_DIM, TOTAL_CHARS_LEN, cast_f32, fast_rms_norm, fast_rms_norm_swap12,
    fused_5bank_pointer_scores, layer_schedule, linear_2d, linear_3d, masked_live_core_mean,
    read_safetensors_header, safetensors_metadata, split_k_mode,
};

/// Exact `__metadata__["arch"]` string exported by `train/retaim_train/model_v7.py`.
pub const ARCH_V7_NAME: &str = "v7.0-sheaf-evoformer-hypernet-adt";
pub const BUS_CHANNELS: usize = GTS_BUS_DIM;
#[cfg(test)]
pub const ADT_NUM_MODES: usize = 4;

/// Common Burn inference interface implemented by `RetaimNet` (v6), `RetaimNetV7` (v7),
/// and the auto-dispatched [`LoadedModel`] enum.
pub trait BurnSearchModel {
    fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>);

    fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>);

    fn forward_search_with_oracle(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>);

    #[inline]
    fn forward_search_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        _my_deck_ids: Option<Tensor<2, Int>>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        self.forward_search(actor_obs, token_ids, char_equip_ids, action_mask)
    }

    #[inline]
    fn forward_search_with_belief_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        _my_deck_ids: Option<Tensor<2, Int>>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        self.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask)
    }

    #[inline]
    fn forward_search_with_oracle_deck(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        _my_deck_ids: Option<Tensor<2, Int>>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        self.forward_search_with_oracle(
            actor_obs,
            token_ids,
            char_equip_ids,
            critic_priv,
            action_mask,
        )
    }
}

impl BurnSearchModel for RetaimNet {
    #[inline]
    fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        RetaimNet::forward_search(self, actor_obs, token_ids, char_equip_ids, action_mask)
    }

    #[inline]
    fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        RetaimNet::forward_search_with_belief(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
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
        RetaimNet::forward_search_with_oracle(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
            critic_priv,
            action_mask,
        )
    }
}

/// Auto-dispatched Burn inference model supporting `v6` (`RetaimNet`), `v7` (`RetaimNetV7`),
/// and `v9` (`RetaimNetV9`).
#[derive(Debug)]
pub enum LoadedModel {
    V6(Box<RetaimNet>),
    V7(Box<RetaimNetV7>),
    V9(Box<crate::model_v9::RetaimNetV9>),
}

impl LoadedModel {
    #[inline]
    pub const fn arch_name(&self) -> &'static str {
        match self {
            Self::V6(_) => retaim_env::ARCH_NAME,
            Self::V7(_) => ARCH_V7_NAME,
            Self::V9(_) => crate::model_v9::ARCH_V9_NAME,
        }
    }

    #[inline]
    pub fn v6(m: RetaimNet) -> Self {
        Self::V6(Box::new(m))
    }

    #[inline]
    pub fn v7(m: RetaimNetV7) -> Self {
        Self::V7(Box::new(m))
    }

    #[inline]
    pub fn v9(m: crate::model_v9::RetaimNetV9) -> Self {
        Self::V9(Box::new(m))
    }

    #[allow(dead_code)]
    #[inline]
    pub const fn arch_label(&self) -> &'static str {
        match self {
            Self::V6(_) => "v6",
            Self::V7(_) => "v7",
            Self::V9(_) => "v9",
        }
    }

    #[allow(dead_code)]
    pub fn cast_float_dtype(self, dtype: FloatDType) -> Self {
        match self {
            Self::V6(m) => Self::v6(m.cast_float_dtype(dtype)),
            Self::V7(m) => Self::v7(m.cast_float_dtype(dtype)),
            Self::V9(m) => Self::v9(m.cast_float_dtype(dtype)),
        }
    }

    #[allow(dead_code)]
    pub fn forward_all(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> ForwardAllOut {
        match self {
            Self::V6(m) => m.forward_all(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V7(m) => m.forward_all(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V9(m) => {
                m.forward_all_v9(
                    actor_obs,
                    token_ids,
                    char_equip_ids,
                    None,
                    critic_priv,
                    action_mask,
                )
                .0
            }
        }
    }

    pub fn forward_all_with_modes(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (ForwardAllOut, Option<Tensor<2>>) {
        match self {
            Self::V6(m) => (
                m.forward_all(
                    actor_obs,
                    token_ids,
                    char_equip_ids,
                    critic_priv,
                    action_mask,
                ),
                None,
            ),
            Self::V7(m) => m.forward_all_with_modes(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V9(m) => {
                let (out, mp, _, _) = m.forward_all_v9(
                    actor_obs,
                    token_ids,
                    char_equip_ids,
                    None,
                    critic_priv,
                    action_mask,
                );
                (out, mp)
            }
        }
    }
}

impl From<RetaimNet> for LoadedModel {
    fn from(m: RetaimNet) -> Self {
        Self::v6(m)
    }
}

impl From<RetaimNetV7> for LoadedModel {
    fn from(m: RetaimNetV7) -> Self {
        Self::v7(m)
    }
}

impl From<crate::model_v9::RetaimNetV9> for LoadedModel {
    fn from(m: crate::model_v9::RetaimNetV9) -> Self {
        Self::v9(m)
    }
}

impl BurnSearchModel for LoadedModel {
    #[inline]
    fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        match self {
            Self::V6(m) => m.forward_search(actor_obs, token_ids, char_equip_ids, action_mask),
            Self::V7(m) => m.forward_search(actor_obs, token_ids, char_equip_ids, action_mask),
            Self::V9(m) => {
                m.forward_search_deck(actor_obs, token_ids, char_equip_ids, None, action_mask)
            }
        }
    }

    #[inline]
    fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        match self {
            Self::V6(m) => {
                m.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask)
            }
            Self::V7(m) => {
                m.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask)
            }
            Self::V9(m) => m.forward_search_with_belief_deck(
                actor_obs,
                token_ids,
                char_equip_ids,
                None,
                action_mask,
            ),
        }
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
        match self {
            Self::V6(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V7(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V9(m) => m.forward_search_with_oracle_deck(
                actor_obs,
                token_ids,
                char_equip_ids,
                None,
                critic_priv,
                action_mask,
            ),
        }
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
        match self {
            Self::V6(m) => m.forward_search(actor_obs, token_ids, char_equip_ids, action_mask),
            Self::V7(m) => m.forward_search(actor_obs, token_ids, char_equip_ids, action_mask),
            Self::V9(m) => m.forward_search_deck(
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                action_mask,
            ),
        }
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
        match self {
            Self::V6(m) => {
                m.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask)
            }
            Self::V7(m) => {
                m.forward_search_with_belief(actor_obs, token_ids, char_equip_ids, action_mask)
            }
            Self::V9(m) => m.forward_search_with_belief_deck(
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                action_mask,
            ),
        }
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
        match self {
            Self::V6(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V7(m) => m.forward_search_with_oracle(
                actor_obs,
                token_ids,
                char_equip_ids,
                critic_priv,
                action_mask,
            ),
            Self::V9(m) => m.forward_search_with_oracle_deck(
                actor_obs,
                token_ids,
                char_equip_ids,
                my_deck_ids,
                critic_priv,
                action_mask,
            ),
        }
    }
}

pub(crate) fn parse_meta_bool(
    meta: &HashMap<String, String>,
    key: &str,
    path: &str,
) -> Result<bool, String> {
    let raw = meta
        .get(key)
        .ok_or_else(|| format!("safetensors missing required `{key}` metadata in {path}"))?;
    match raw.as_str() {
        "true" | "1" | "True" => Ok(true),
        "false" | "0" | "False" => Ok(false),
        other => Err(format!(
            "safetensors invalid boolean `{key}` metadata `{other}` in {path}"
        )),
    }
}

pub(crate) fn parse_meta_usize(
    meta: &HashMap<String, String>,
    key: &str,
    path: &str,
) -> Result<usize, String> {
    let raw = meta
        .get(key)
        .ok_or_else(|| format!("safetensors missing required `{key}` metadata in {path}"))?;
    raw.parse::<usize>()
        .map_err(|_| format!("safetensors invalid `{key}` metadata `{raw}` in {path}"))
}

#[derive(Config, Debug)]
pub struct RetaimNetV7Config {
    #[config(default = 8192)]
    pub vocab_size: usize,
    #[config(default = 384)]
    pub d_model: usize,
    #[config(default = 6)]
    pub n_heads: usize,
    #[config(default = 6)]
    pub n_layers: usize,
    #[config(default = true)]
    pub use_relu_sq: bool,
    #[config(default = 2)]
    pub ffn_mult: usize,
    #[config(default = 0)]
    pub actor_h3_blocks: usize,
    #[config(default = 1)]
    pub critic_h3_blocks: usize,
    // Locked v7.0 architecture toggles
    #[config(default = true)]
    pub use_sheaf_bus: bool,
    #[config(default = true)]
    pub use_r0_hypernet: bool,
    #[config(default = false)]
    pub use_sheaf_sdpa: bool,
    #[config(default = false)]
    pub use_mini_evoformer: bool,
    #[config(default = true)]
    pub use_adt_modes: bool,
    #[config(default = true)]
    pub use_structured_heads: bool,
    // Sub-module dimensions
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
}

impl RetaimNetV7Config {
    /// Parse and fail-closed validate a `RetaimNetV7Config` from `.safetensors` `__metadata__`.
    pub fn from_safetensors_meta(
        meta: &HashMap<String, String>,
        path: &str,
    ) -> Result<Self, String> {
        let arch = meta
            .get("arch")
            .ok_or_else(|| format!("safetensors missing required `arch` metadata in {path}"))?;
        if arch != ARCH_V7_NAME {
            return Err(format!(
                "safetensors arch mismatch in {path}: saved=`{arch}` expected=`{ARCH_V7_NAME}`"
            ));
        }
        let expected_hash = format!("{VOCAB_HASH:#018x}");
        let sh = meta.get("vocab_hash").ok_or_else(|| {
            format!("safetensors missing required `vocab_hash` metadata in {path}")
        })?;
        if sh != &expected_hash {
            return Err(format!(
                "safetensors vocab_hash mismatch in {path}: saved=`{sh}` expected=`{expected_hash}`"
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

        let d_model = parse_meta_usize(meta, "d_model", path)?;
        let n_heads = parse_meta_usize(meta, "n_heads", path)?;
        let n_layers = parse_meta_usize(meta, "n_layers", path)?;
        let use_relu_sq = parse_meta_bool(meta, "use_relu_sq", path)?;
        let ffn_mult = parse_meta_usize(meta, "ffn_mult", path)?;
        let actor_h3_blocks = parse_meta_usize(meta, "actor_h3_blocks", path)?;
        let critic_h3_blocks = parse_meta_usize(meta, "critic_h3_blocks", path)?;

        let use_sheaf_bus = parse_meta_bool(meta, "use_sheaf_bus", path)?;
        let use_r0_hypernet = parse_meta_bool(meta, "use_r0_hypernet", path)?;
        let use_sheaf_sdpa = parse_meta_bool(meta, "use_sheaf_sdpa", path)?;
        let use_mini_evoformer = parse_meta_bool(meta, "use_mini_evoformer", path)?;
        let use_adt_modes = parse_meta_bool(meta, "use_adt_modes", path)?;
        let use_structured_heads = parse_meta_bool(meta, "use_structured_heads", path)?;

        if use_sheaf_sdpa {
            return Err(format!(
                "safetensors {path} has `use_sheaf_sdpa=true`, which is unsupported by locked v7.0 Burn serving (expected `false`)"
            ));
        }
        if use_mini_evoformer {
            return Err(format!(
                "safetensors {path} has `use_mini_evoformer=true`, which is unsupported by locked v7.0 Burn serving (expected `false`)"
            ));
        }

        let bus_channels = parse_meta_usize(meta, "bus_channels", path)?;
        let r0_d_model = parse_meta_usize(meta, "r0_d_model", path)?;
        let r0_n_heads = parse_meta_usize(meta, "r0_n_heads", path)?;
        let r0_n_layers = parse_meta_usize(meta, "r0_n_layers", path)?;
        let adt_num_modes = parse_meta_usize(meta, "adt_num_modes", path)?;

        if d_model == 0 || n_heads == 0 || n_layers == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(format!(
                "safetensors {path} invalid v7 dims: d_model={d_model} n_heads={n_heads} n_layers={n_layers}"
            ));
        }
        if ffn_mult < 1 {
            return Err(format!(
                "safetensors {path} invalid `ffn_mult`={ffn_mult} (must be >= 1)"
            ));
        }
        if use_sheaf_bus && bus_channels != BUS_CHANNELS {
            return Err(format!(
                "safetensors {path} unsupported `bus_channels`={bus_channels} (SSOT gts_bus requires {BUS_CHANNELS})"
            ));
        }
        if use_r0_hypernet
            && (r0_d_model == 0 || r0_n_heads == 0 || !r0_d_model.is_multiple_of(r0_n_heads))
        {
            return Err(format!(
                "safetensors {path} invalid R0-HyperNet dims: r0_d_model={r0_d_model} r0_n_heads={r0_n_heads}"
            ));
        }
        if use_adt_modes && adt_num_modes == 0 {
            return Err(format!(
                "safetensors {path} invalid `adt_num_modes`=0 when `use_adt_modes=true`"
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
            .with_use_sheaf_bus(use_sheaf_bus)
            .with_use_r0_hypernet(use_r0_hypernet)
            .with_use_sheaf_sdpa(use_sheaf_sdpa)
            .with_use_mini_evoformer(use_mini_evoformer)
            .with_use_adt_modes(use_adt_modes)
            .with_use_structured_heads(use_structured_heads)
            .with_bus_channels(bus_channels)
            .with_r0_d_model(r0_d_model)
            .with_r0_n_heads(r0_n_heads)
            .with_r0_n_layers(r0_n_layers)
            .with_adt_num_modes(adt_num_modes))
    }

    pub fn init(&self, device: &Device) -> RetaimNetV7 {
        assert!(
            self.n_layers >= 1,
            "RetaimNetV7 requires n_layers >= 1, got {}",
            self.n_layers
        );
        assert!(
            self.ffn_mult >= 1,
            "RetaimNetV7 requires ffn_mult >= 1, got {}",
            self.ffn_mult
        );
        assert!(
            !self.use_sheaf_sdpa,
            "RetaimNetV7 Burn serving requires use_sheaf_sdpa=false"
        );
        assert!(
            !self.use_mini_evoformer,
            "RetaimNetV7 Burn serving requires use_mini_evoformer=false"
        );
        if self.use_sheaf_bus {
            assert_eq!(
                self.bus_channels, BUS_CHANNELS,
                "RetaimNetV7 SSOT gts_bus requires bus_channels={BUS_CHANNELS}, got {}",
                self.bus_channels
            );
        }

        let d = self.d_model;
        let n_heads = self.n_heads.max(1);
        let head_dim = (d / n_heads).max(1);
        let vocab_size = self.vocab_size.max(1);
        let d_pwin = (d / 2).max(1);

        // GPU-only non-Param constant buffers (excluded from checkpoints, migrated with `to_device`)
        let dense_lut = build_dense_to_vocab_lut();
        debug_assert_eq!(dense_lut.len(), DENSE_VOCAB_SIZE);
        let dense_to_vocab = Tensor::<1, Int>::from_data(dense_lut.as_slice(), device);

        let sem_table = build_static_sem_table();
        debug_assert_eq!(sem_table.len(), VOCAB_SIZE * STATIC_SEM_DIM);
        let static_sem = Tensor::<1>::from_data(sem_table.as_slice(), device)
            .reshape([VOCAB_SIZE, STATIC_SEM_DIM]);

        let mut mull_bits = [0.0f32; MULLIGAN_HAND_LEN * MULLIGAN_MASKS_LEN];
        for i in 0..MULLIGAN_HAND_LEN {
            for m in 0..MULLIGAN_MASKS_LEN {
                mull_bits[i * MULLIGAN_MASKS_LEN + m] = if ((m >> i) & 1) != 0 { 1.0 } else { 0.0 };
            }
        }
        let mulligan_bits = Tensor::<1>::from_data(mull_bits.as_slice(), device)
            .reshape([MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN]);

        // Stack A1 SSOT constant GTS Bus Incidence tables (`[VOCAB_SIZE, 32]`, persistent=False)
        let (bus_prod, bus_cons) = if self.use_sheaf_bus {
            let (raw_prod, raw_cons) = build_gts_bus_tables();
            debug_assert_eq!(raw_prod.len(), VOCAB_SIZE * BUS_CHANNELS);
            debug_assert_eq!(raw_cons.len(), VOCAB_SIZE * BUS_CHANNELS);
            (
                Tensor::<1>::from_data(raw_prod.as_slice(), device)
                    .reshape([VOCAB_SIZE, BUS_CHANNELS]),
                Tensor::<1>::from_data(raw_cons.as_slice(), device)
                    .reshape([VOCAB_SIZE, BUS_CHANNELS]),
            )
        } else {
            (
                Tensor::<2>::zeros([1, 1], device),
                Tensor::<2>::zeros([1, 1], device),
            )
        };

        let id_emb = EmbeddingConfig::new(vocab_size, EMB_DIM).init(device);
        let equip_slot_emb = EmbeddingConfig::new(4, EMB_DIM).init(device);

        // Stack A1: GTS-Sheaf-Bus vs flat v6 `char_equip_fc`
        let (char_equip_fc, sheaf_equip, sheaf_bus) = if self.use_sheaf_bus {
            (
                None,
                Some(SheafEquipRestriction::new(d, CHAR_EQUIP_IN_DIM, device)),
                Some(BusIncidencePass::new(d, self.bus_channels, device)),
            )
        } else {
            (
                Some(
                    LinearConfig::new(CHAR_EQUIP_IN_DIM, d)
                        .with_bias(false)
                        .init(device),
                ),
                None,
                None,
            )
        };

        // Stack A2: R0-HyperNet
        let r0_hypernet = self.use_r0_hypernet.then(|| {
            R0HyperNet::new(
                d,
                self.r0_d_model,
                self.r0_n_heads,
                self.r0_n_layers,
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

        // Stack A5: ADT Guard-Gated Tactical Mode Control
        let (adt_mode_router, adt_mod) = if self.use_adt_modes {
            let router = LinearConfig::new(d, self.adt_num_modes).init(device);
            let mods = (0..self.n_layers)
                .map(|_| {
                    LinearConfig::new(self.adt_num_modes, d)
                        .with_bias(false)
                        .init(device)
                })
                .collect();
            (Some(router), mods)
        } else {
            (None, Vec::new())
        };

        let blocks = (0..self.n_layers)
            .map(|i| {
                let (has_cross, has_self) = layer_schedule(i, self.n_layers);
                HybridBlockV7::new(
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

        let critic_fc1 = LinearConfig::new(d + PRIVILEGED_DIM, d).init(device);
        let critic_hl = LinearConfig::new(d, HL_NUM_BINS).init(device);
        let critic_win = LinearConfig::new(d, 1).init(device);

        let pwin_fc1 = LinearConfig::new(d, d_pwin).init(device);
        let pwin_fc2 = LinearConfig::new(d_pwin, 1).init(device);

        let belief_fc1 = LinearConfig::new(d, d).init(device);
        let belief_fc2 = LinearConfig::new(d, PRIVILEGED_DIM).init(device);

        let aux_eor_hp = LinearConfig::new(d, 1).init(device);
        let aux_eor_ko = LinearConfig::new(d, 2).init(device);
        let aux_char_surv = LinearConfig::new(d, 1).init(device);

        RetaimNetV7 {
            dense_to_vocab,
            static_sem,
            mulligan_bits,
            bus_prod,
            bus_cons,
            id_emb,
            equip_slot_emb,
            char_equip_fc,
            sheaf_equip,
            sheaf_bus,
            r0_hypernet,
            global_fc,
            token_fc,
            core_pos_emb,
            ctx_pos_emb,
            cross_kv,
            adt_mode_router,
            adt_mod,
            blocks,
            d_model: d,
            n_heads,
            head_dim,
            n_layers: self.n_layers,
            use_relu_sq: self.use_relu_sq,
            ffn_mult: self.ffn_mult,
            actor_h3_blocks: self.actor_h3_blocks,
            critic_h3_blocks: self.critic_h3_blocks,
            use_sheaf_bus: self.use_sheaf_bus,
            use_r0_hypernet: self.use_r0_hypernet,
            use_adt_modes: self.use_adt_modes,
            use_structured_heads: self.use_structured_heads,
            bus_channels: self.bus_channels,
            r0_d_model: self.r0_d_model,
            r0_n_heads: self.r0_n_heads,
            r0_n_layers: self.r0_n_layers,
            adt_num_modes: self.adt_num_modes,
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
            critic_fc1,
            critic_hl,
            critic_win,
            pwin_fc1,
            pwin_fc2,
            belief_fc1,
            belief_fc2,
            aux_eor_hp,
            aux_eor_ko,
            aux_char_surv,
            ptr_scale: (PTR_DIM as f32).sqrt().recip(),
        }
    }
}

// ---------------------------------------------------------------------------
// Stack A1: GTS-Sheaf-Bus modules
// ---------------------------------------------------------------------------

/// Signed cellular-sheaf restriction pass over 6 characters × 4 equipment/status slots.
#[derive(Module, Debug)]
struct SheafEquipRestriction {
    w_r: Linear,
    w_v: Linear,
}

impl SheafEquipRestriction {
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
        h_chars: Tensor<3>,    // [B, 6, D]
        eq_in: Tensor<4>,      // [B, 6, 4, 96]
        eq_present: Tensor<4>, // [B, 6, 4, 1]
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

/// Single-hop hypergraph incidence message pass over Core 32 via `(bus_prod, bus_cons)`.
#[derive(Module, Debug)]
struct BusIncidencePass {
    bus_in: Linear,
    bus_out: Linear,
    bus_gate: Linear,
    bus_channels: usize,
    inv_scale: f32,
}

impl BusIncidencePass {
    fn new(d_model: usize, bus_channels: usize, device: &Device) -> Self {
        let d_bus = (d_model / 2).max(16);
        Self {
            bus_in: LinearConfig::new(d_model, d_bus)
                .with_bias(false)
                .init(device),
            bus_out: LinearConfig::new(d_bus, d_model)
                .with_bias(false)
                .init(device),
            bus_gate: LinearConfig::new(d_model, bus_channels).init(device),
            bus_channels,
            inv_scale: (CORE_TOKENS as f32).sqrt().recip(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward(
        &self,
        core: Tensor<3>,                // [B, 32, D]
        core_vocab_ids: Tensor<2, Int>, // [B, 32]
        core_present: Tensor<3>,        // [B, 32, 1]
        bus_prod_table: &Tensor<2>,     // [VOCAB_SIZE, K]
        bus_cons_table: &Tensor<2>,     // [VOCAB_SIZE, K]
        w_dtype: FloatDType,
        pure_f16_infer: bool,
        split_k: SplitKMode,
    ) -> Tensor<3> {
        let [bsz, seq, _] = core.dims();
        let max_id = (bus_prod_table.dims()[0].saturating_sub(1)) as i64;
        let flat_ids = core_vocab_ids.clamp(0, max_id).reshape([bsz * seq]);

        let p_raw = bus_prod_table.clone().select(0, flat_ids.clone()).reshape([
            bsz,
            seq,
            self.bus_channels,
        ]);
        let p_mat = (if p_raw.dtype() != DType::from(w_dtype) {
            p_raw.cast(w_dtype)
        } else {
            p_raw
        }) * core_present.clone();

        let c_raw =
            bus_cons_table
                .clone()
                .select(0, flat_ids)
                .reshape([bsz, seq, self.bus_channels]);
        let c_mat = (if c_raw.dtype() != DType::from(w_dtype) {
            c_raw.cast(w_dtype)
        } else {
            c_raw
        }) * core_present;

        let h = fast_rms_norm(core.clone(), pure_f16_infer);
        let v_prod = linear_3d(&self.bus_in, h.clone(), split_k); // [B, 32, d_bus]
        let bus_state = p_mat
            .swap_dims(1, 2)
            .matmul(v_prod)
            .mul_scalar(self.inv_scale); // [B, K, d_bus]
        let gate = sigmoid(linear_3d(&self.bus_gate, h, split_k)); // [B, 32, K]
        let bus_read = (c_mat * gate).matmul(bus_state); // [B, 32, d_bus]
        core + linear_3d(&self.bus_out, bus_read, split_k)
    }
}

// ---------------------------------------------------------------------------
// Stack A2: R0-HyperNet modules
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct R0TransformerBlock {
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

impl R0TransformerBlock {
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
            _ => unreachable!("R0TransformerBlock must configure ReLU² or SwiGLU"),
        };
        x + ff
    }
}

/// 2-layer Matchup Compiler (`d_m=192, h=4, L=2`) over the 6 characters' static embeddings.
#[derive(Module, Debug)]
struct R0HyperNet {
    id_proj: Linear,
    sem_proj: Linear,
    char_pos_emb: Embedding,
    blocks: Vec<R0TransformerBlock>,
    out_char_proj: Linear,
    out_matchup_proj: Linear,
}

impl R0HyperNet {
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
                .map(|_| R0TransformerBlock::new(d_m, n_heads, use_relu_sq, device))
                .collect(),
            out_char_proj: LinearConfig::new(d_m, d_out).with_bias(false).init(device),
            out_matchup_proj: LinearConfig::new(d_m * 2, d_out).init(device),
        }
    }

    #[inline]
    fn forward(
        &self,
        id_vec: Tensor<3>,  // [B, 6, 32]
        sem_vec: Tensor<3>, // [B, 6, 64]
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
        let z_char = linear_3d(&self.out_char_proj, h_norm.clone(), split_k); // [B, 6, d_out]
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
        ); // [B, d_out]
        (z_char, z_matchup)
    }
}

// ---------------------------------------------------------------------------
// HybridBlockV7 (Alt-A1-Fixed + Qwen Gate + optional ADT FFN modulation)
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct HybridBlockV7 {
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

impl HybridBlockV7 {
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

        // 1. Core -> Context Cross-Attention (32 x 64, shared projected K/V, bool mask, Qwen gate)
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

        // 2. Core Self-Attention (32 x 32, pre-swap QK-Norm, Qwen gate)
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
            let saved_kv = return_kv.then(|| (k.clone(), v.clone()));
            let self_out = burn_attention(q, k, v, None, None, AttentionModuleOptions::default())
                .swap_dims(1, 2);
            let s_gate = sigmoid(linear_3d(self_gate, h_s, split_k)).unsqueeze_dim::<4>(3);
            x = x + linear_3d(o_proj, (self_out * s_gate).reshape([bsz, seq, d]), split_k);
            saved_kv
        } else {
            None
        };

        // 3. FFN (Core 32 tokens only, optional ADT bounded [0.5, 1.5] modulation)
        let h_f = fast_rms_norm(x.clone(), pure_f16_infer);
        let mut ff = match (&self.gate_up, &self.down, &self.relu_fc1, &self.relu_fc2) {
            (Some(gate_up), Some(down), _, _) => {
                let mut gu = linear_3d(gate_up, h_f, split_k).chunk(2, 2);
                let up = gu.pop().unwrap();
                let gate = gu.pop().unwrap();
                linear_3d(down, silu(gate) * up, split_k)
            }
            (_, _, Some(fc1), Some(fc2)) => {
                let r = relu(linear_3d(fc1, h_f, split_k));
                linear_3d(fc2, r.clone() * r, split_k)
            }
            _ => unreachable!("HybridBlockV7 must configure either SwiGLU or ReLU² FFN"),
        };
        if let Some(m) = ffn_mod {
            ff = ff * m.clone().unsqueeze_dim::<3>(1);
        }
        (x + ff, kv_out)
    }
}

// ---------------------------------------------------------------------------
// RetaimNetV7
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
pub struct RetaimNetV7 {
    // GPU-only non-Param constant buffers (excluded from checkpoints, migrated with `to_device`)
    dense_to_vocab: Tensor<1, Int>,
    static_sem: Tensor<2>,
    mulligan_bits: Tensor<2>,
    bus_prod: Tensor<2>,
    bus_cons: Tensor<2>,
    // Shared v6-compatible input embeddings
    id_emb: Embedding,
    equip_slot_emb: Embedding,
    // Stack A1: GTS-Sheaf-Bus vs flat v6 `char_equip_fc`
    char_equip_fc: Option<Linear>,
    sheaf_equip: Option<SheafEquipRestriction>,
    sheaf_bus: Option<BusIncidencePass>,
    // Stack A2: R0-HyperNet
    r0_hypernet: Option<R0HyperNet>,
    // Projections & positional embeddings
    global_fc: Linear,
    token_fc: Linear,
    core_pos_emb: Embedding,
    ctx_pos_emb: Embedding,
    cross_kv: Linear,
    // Stack A5: ADT Guard-Gated Tactical Mode Control
    adt_mode_router: Option<Linear>,
    adt_mod: Vec<Linear>,
    // Core Transformer Trunk
    blocks: Vec<HybridBlockV7>,
    // Architectural metadata fields (non-Param)
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    n_layers: usize,
    use_relu_sq: bool,
    ffn_mult: usize,
    actor_h3_blocks: usize,
    critic_h3_blocks: usize,
    use_sheaf_bus: bool,
    use_r0_hypernet: bool,
    use_adt_modes: bool,
    use_structured_heads: bool,
    bus_channels: usize,
    r0_d_model: usize,
    r0_n_heads: usize,
    r0_n_layers: usize,
    adt_num_modes: usize,
    // Pointer context & pooling
    ptr_ctx_q: Linear,
    ptr_ctx_gate: Linear,
    ptr_ctx_o: Linear,
    ctx_fc: Linear,
    actor_h3: Vec<ResReLuSqBlock>,
    critic_h3: Vec<ResReLuSqBlock>,
    // 122-action policy heads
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
    // Critic, public win, belief, and EOR auxiliary heads
    critic_fc1: Linear,
    critic_hl: Linear,
    critic_win: Linear,
    pwin_fc1: Linear,
    pwin_fc2: Linear,
    belief_fc1: Linear,
    belief_fc2: Linear,
    aux_eor_hp: Linear,
    aux_eor_ko: Linear,
    aux_char_surv: Linear,
    ptr_scale: f32,
}

/// Stack A6 training-only auxiliary head tensor names present in `.safetensors` when
/// `use_structured_heads = true` and intentionally unused during Burn serving.
fn is_stack_a6_training_only_key(key: &str) -> bool {
    matches!(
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

impl RetaimNetV7 {
    /// Load PyTorch-exported v7 `.safetensors` weights with fail-closed validation of ALL v7
    /// `__metadata__` keys and inference-critical tensors, while gracefully ignoring known
    /// Stack A6 training-only head keys (`belief_static_fc{1,2}`, `hji_cbf_head`,
    /// `pmp_lambda_head`, `v_jump_head`) when `use_structured_heads=true`.
    pub fn load_safetensors(
        mut self,
        path: &str,
        target_dtype: FloatDType,
    ) -> Result<Self, String> {
        let p = std::path::Path::new(path);
        let hdr = read_safetensors_header(p)?;
        let meta = safetensors_metadata(&hdr);
        let saved = RetaimNetV7Config::from_safetensors_meta(&meta, path)?;

        if saved.d_model != self.d_model
            || saved.n_heads != self.n_heads
            || saved.n_layers != self.n_layers
            || saved.use_relu_sq != self.use_relu_sq
            || saved.ffn_mult != self.ffn_mult
            || saved.actor_h3_blocks != self.actor_h3_blocks
            || saved.critic_h3_blocks != self.critic_h3_blocks
        {
            return Err(format!(
                "safetensors v7 core arch mismatch in {path}: saved=(d={},h={},L={},relu_sq={},ffn={},a_h3={},c_h3={}) expected=(d={},h={},L={},relu_sq={},ffn={},a_h3={},c_h3={})",
                saved.d_model,
                saved.n_heads,
                saved.n_layers,
                saved.use_relu_sq,
                saved.ffn_mult,
                saved.actor_h3_blocks,
                saved.critic_h3_blocks,
                self.d_model,
                self.n_heads,
                self.n_layers,
                self.use_relu_sq,
                self.ffn_mult,
                self.actor_h3_blocks,
                self.critic_h3_blocks,
            ));
        }
        if saved.use_sheaf_bus != self.use_sheaf_bus
            || saved.use_r0_hypernet != self.use_r0_hypernet
            || saved.use_adt_modes != self.use_adt_modes
            || saved.use_structured_heads != self.use_structured_heads
            || saved.bus_channels != self.bus_channels
            || saved.r0_d_model != self.r0_d_model
            || saved.r0_n_heads != self.r0_n_heads
            || saved.r0_n_layers != self.r0_n_layers
            || saved.adt_num_modes != self.adt_num_modes
        {
            return Err(format!(
                "safetensors v7 toggle/subdim mismatch in {path}: saved=(sheaf_bus={},r0={},adt={},struct_heads={},bus_ch={},r0_d={},r0_h={},r0_L={},adt_m={}) expected=(sheaf_bus={},r0={},adt={},struct_heads={},bus_ch={},r0_d={},r0_h={},r0_L={},adt_m={})",
                saved.use_sheaf_bus,
                saved.use_r0_hypernet,
                saved.use_adt_modes,
                saved.use_structured_heads,
                saved.bus_channels,
                saved.r0_d_model,
                saved.r0_n_heads,
                saved.r0_n_layers,
                saved.adt_num_modes,
                self.use_sheaf_bus,
                self.use_r0_hypernet,
                self.use_adt_modes,
                self.use_structured_heads,
                self.bus_channels,
                self.r0_d_model,
                self.r0_n_heads,
                self.r0_n_layers,
                self.adt_num_modes,
            ));
        }

        let adapter = PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::from(target_dtype)));
        let mut store = SafetensorsStore::from_file(p)
            .with_from_adapter(adapter)
            .allow_partial(true);
        let res = self.load_from(&mut store).map_err(|e| format!("{e}"))?;
        if !res.missing.is_empty() {
            return Err(format!(
                "safetensors v7 missing required tensors in {path}: {:?}",
                res.missing
            ));
        }
        if !res.errors.is_empty() {
            return Err(format!(
                "safetensors v7 load errors in {path}: {:?}",
                res.errors
            ));
        }
        for key in &res.unused {
            let allowed_a6 = self.use_structured_heads && is_stack_a6_training_only_key(key);
            if !allowed_a6 && !key.starts_with("critic_") && !key.starts_with("aux_") {
                return Err(format!(
                    "safetensors v7 unexpected unused tensor `{key}` in {path}"
                ));
            }
        }
        if target_dtype != FloatDType::F32 {
            self.cast_infer_buffers(target_dtype);
        }
        Ok(self)
    }

    #[inline]
    fn cast_infer_buffers(&mut self, dtype: FloatDType) {
        if self.static_sem.dtype() != DType::from(dtype) {
            self.static_sem = self.static_sem.clone().cast(dtype);
        }
        if self.mulligan_bits.dtype() != DType::from(dtype) {
            self.mulligan_bits = self.mulligan_bits.clone().cast(dtype);
        }
        if self.use_sheaf_bus {
            if self.bus_prod.dtype() != DType::from(dtype) {
                self.bus_prod = self.bus_prod.clone().cast(dtype);
            }
            if self.bus_cons.dtype() != DType::from(dtype) {
                self.bus_cons = self.bus_cons.clone().cast(dtype);
            }
        }
    }

    /// Cast all floating-point parameters and constant inference buffers to `dtype`.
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
    fn lookup_static_sem(&self, vocab_ids: Tensor<2, Int>, out_dtype: FloatDType) -> Tensor<3> {
        let [bsz, seq] = vocab_ids.dims();
        let max_sem_id = (self.static_sem.dims()[0].saturating_sub(1)) as i64;
        let flat = vocab_ids.reshape([bsz * seq]);
        let flat = if max_sem_id < (VOCAB_SIZE - 1) as i64 {
            flat.clamp(0, max_sem_id)
        } else {
            flat
        };
        let sem_src =
            if self.static_sem.dtype() != DType::from(out_dtype) && flat.dims()[0] > VOCAB_SIZE {
                self.static_sem.clone().cast(out_dtype)
            } else {
                self.static_sem.clone()
            };
        let sem = sem_src.select(0, flat).reshape([bsz, seq, STATIC_SEM_DIM]);
        if sem.dtype() != DType::from(out_dtype) {
            sem.cast(out_dtype)
        } else {
            sem
        }
    }

    #[inline]
    fn embed_ids(&self, ids: Tensor<2, Int>, out_dtype: FloatDType) -> Tensor<3> {
        let max_id_emb = (self.id_emb.weight.dims()[0].saturating_sub(1)) as i64;
        let ids = if max_id_emb < (VOCAB_SIZE - 1) as i64 {
            ids.clamp(0, max_id_emb)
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

    /// Encode observation into `(ctx, core_out, ptr_ctx, hand_bank_oh, mode_probs)`.
    #[allow(clippy::type_complexity)]
    fn encode_backbone(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        need_policy_tensors: bool,
    ) -> (
        Tensor<2>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
        Option<Tensor<2>>,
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
        let g_feat = actor_obs.clone().slice([0..bsz, 0..GLOBAL_FEAT_DIM]);
        let t_feat = actor_obs
            .slice([
                0..bsz,
                GLOBAL_FEAT_DIM..(GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM),
            ])
            .reshape([bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM]);

        // Live-Core mask excluding empty pad tokens AND `REGISTER_TOK_IDX` (31)
        let core_live = t_feat
            .clone()
            .slice([0..bsz, 0..REGISTER_TOK_IDX, 0..1])
            .greater_equal_elem(0.5)
            .float()
            .cast(w_dtype); // [B, 31, 1]

        // Core 32 presence mask for Stack A1 `BusIncidencePass`
        let core_present_32 = self.sheaf_bus.is_some().then(|| {
            t_feat
                .clone()
                .slice([0..bsz, 0..CORE_TOKENS, 0..1])
                .greater_equal_elem(0.5)
                .float()
                .cast(w_dtype) // [B, 32, 1]
        });

        // Context 64 bool padding mask (`true` = masked out to -inf)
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
            ]) // [B, 10, 5]
        });

        let g_proj = silu(fast_rms_norm(
            linear_2d(&self.global_fc, g_feat, split_k),
            pure_f16_infer,
        )); // [B, D]
        let d = g_proj.dims()[1];

        let eq_present_4d = char_equip_ids
            .clone()
            .greater_elem(0)
            .float()
            .cast(w_dtype)
            .reshape([bsz, TOTAL_CHARS_LEN, 4, 1]);

        let ids_all = Tensor::cat(vec![token_ids, char_equip_ids], 1); // [B, 120]
        let mapped_all = self.remap_dense_ids(ids_all);
        let emb_all = self.embed_ids(mapped_all.clone(), w_dtype); // [B, 120, 32]
        let sem_all = self.lookup_static_sem(mapped_all.clone(), w_dtype); // [B, 120, 64]

        let id_vec = emb_all
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..EMB_DIM]); // [B, 96, 32]
        let sem_vec = sem_all
            .clone()
            .slice([0..bsz, 0..NUM_ENTITY_TOKENS, 0..STATIC_SEM_DIM]); // [B, 96, 64]
        let t_in = Tensor::cat(vec![t_feat, id_vec, sem_vec], 2); // [B, 96, 120]
        let e_tok_raw = silu(fast_rms_norm(
            linear_3d(&self.token_fc, t_in, split_k),
            pure_f16_infer,
        )); // [B, 96, D]

        let eq_vec = emb_all
            .clone()
            .slice([
                0..bsz,
                NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                0..EMB_DIM,
            ])
            .reshape([bsz, TOTAL_CHARS_LEN, 4, EMB_DIM]);
        let eq_sem = sem_all
            .clone()
            .slice([
                0..bsz,
                NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                0..STATIC_SEM_DIM,
            ])
            .reshape([bsz, TOTAL_CHARS_LEN, 4, STATIC_SEM_DIM]);
        let slot_vec = self.equip_slot_emb.weight.val().reshape([1, 1, 4, EMB_DIM]);

        // Stack A1 (part 1): Signed cellular-sheaf restriction vs v6 flat sum
        let chars_fused = if let Some(ref sheaf_equip) = self.sheaf_equip {
            let eq_in = Tensor::cat(vec![eq_vec + slot_vec, eq_sem], 3); // [B, 6, 4, 96]
            sheaf_equip.forward(
                e_tok_raw.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]),
                eq_in,
                eq_present_4d,
                split_k,
            )
        } else {
            let char_equip_fc = self
                .char_equip_fc
                .as_ref()
                .expect("char_equip_fc must exist when use_sheaf_bus=false");
            let char_eq_sum = ((eq_vec + slot_vec) * eq_present_4d.clone())
                .sum_dim(2)
                .reshape([bsz, TOTAL_CHARS_LEN, EMB_DIM]);
            let char_eq_sem_sum =
                (eq_sem * eq_present_4d)
                    .sum_dim(2)
                    .reshape([bsz, TOTAL_CHARS_LEN, STATIC_SEM_DIM]);
            let char_eq_in = Tensor::cat(vec![char_eq_sum, char_eq_sem_sum], 2);
            let char_eq_proj = linear_3d(char_equip_fc, char_eq_in, split_k);
            e_tok_raw.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]) + char_eq_proj
        };

        let core_rest = e_tok_raw
            .clone()
            .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS, 0..d]);
        let core_raw = Tensor::cat(vec![chars_fused, core_rest], 1); // [B, 32, D]
        let ctx_tok_raw = e_tok_raw.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..d]); // [B, 64, D]

        // Add learned positional embeddings (+ broadcast `g_proj` onto Core 32)
        let mut core = core_raw
            + self.core_pos_emb.weight.val().unsqueeze_dim::<3>(0)
            + g_proj.clone().unsqueeze_dim::<3>(1);
        let ctx_tok = ctx_tok_raw + self.ctx_pos_emb.weight.val().unsqueeze_dim::<3>(0);

        // Stack A2: R0-HyperNet input-only injection into chars [0..6] and REGISTER_TOK_IDX (31) ONLY
        // (deliberately excludes GLOBAL_CLS_TOK_IDX = 29; matches `model_v7.py` lines 1224-1231).
        if let Some(ref r0) = self.r0_hypernet {
            let r0_id = emb_all.slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..EMB_DIM]);
            let r0_sem = sem_all.slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..STATIC_SEM_DIM]);
            let (z_char, z_matchup) = r0.forward(r0_id, r0_sem, pure_f16_infer, split_k);
            core = Tensor::cat(
                vec![
                    core.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]) + z_char,
                    core.clone()
                        .slice([0..bsz, TOTAL_CHARS_LEN..REGISTER_TOK_IDX, 0..d]),
                    core.slice([0..bsz, REGISTER_TOK_IDX..(REGISTER_TOK_IDX + 1), 0..d])
                        + z_matchup.unsqueeze_dim::<3>(1),
                ],
                1,
            );
        }

        // Stack A1 (part 2): Bus Incidence Message Pass over Core 32
        if let Some(ref sheaf_bus) = self.sheaf_bus {
            let core_vocab_ids = mapped_all.slice([0..bsz, 0..CORE_TOKENS]);
            let cp32 = core_present_32.expect("core_present_32 initialized when sheaf_bus active");
            core = sheaf_bus.forward(
                core,
                core_vocab_ids,
                cp32,
                &self.bus_prod,
                &self.bus_cons,
                w_dtype,
                pure_f16_infer,
                split_k,
            );
        }

        // Stack A5: ADT Guard-Gated Tactical Mode Control
        let (mode_probs, ffn_mods) = if let Some(ref router) = self.adt_mode_router {
            let cls_in = core
                .clone()
                .slice([0..bsz, GLOBAL_CLS_TOK_IDX..(GLOBAL_CLS_TOK_IDX + 1), 0..d])
                .reshape([bsz, d]);
            let mode_logits = cast_f32(linear_2d(
                router,
                fast_rms_norm(cls_in, pure_f16_infer),
                split_k,
            ));
            let probs_f32 = softmax(mode_logits, 1); // [B, M] FP32
            let q_mod = if w_dtype != FloatDType::F32 {
                probs_f32.clone().cast(w_dtype)
            } else {
                probs_f32.clone()
            };
            let mods: Vec<Tensor<2>> = self
                .adt_mod
                .iter()
                .map(|mod_lin| {
                    tanh(linear_2d(mod_lin, q_mod.clone(), split_k))
                        .mul_scalar(0.5f32)
                        .add_scalar(1.0f32)
                })
                .collect();
            (Some(probs_f32), Some(mods))
        } else {
            (None, None)
        };

        // Shared Context 64 K/V projected + QK-Normed once before the L blocks
        let ctx_tok_norm = fast_rms_norm(ctx_tok.clone(), pure_f16_infer);
        let mut parts = linear_3d(&self.cross_kv, ctx_tok_norm, split_k).chunk(2, 2);
        let vc_raw = parts.pop().unwrap();
        let kc_raw = parts.pop().unwrap();
        let v_ctx = vc_raw
            .reshape([bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k_ctx = fast_rms_norm_swap12(
            kc_raw.reshape([bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim]),
            pure_f16_infer,
        );

        let n_blocks = self.blocks.len();
        let mut last_self_kv: Option<(Tensor<4>, Tensor<4>)> = None;
        for (i, blk) in self.blocks.iter().enumerate() {
            let return_kv = need_policy_tensors && i + 1 == n_blocks;
            let ffn_mod_i = ffn_mods.as_ref().map(|v| &v[i]);
            let (next_core, kv_opt) = blk.forward(
                core,
                &k_ctx,
                &v_ctx,
                &ctx_mask_bool,
                pure_f16_infer,
                split_k,
                return_kv,
                ffn_mod_i,
            );
            core = next_core;
            if kv_opt.is_some() {
                last_self_kv = kv_opt;
            }
        }

        // Reused-KV [9]x32 pointer cross-attention updating select_cands[0..5] & my_summons[5..9]
        let ptr_ctx = if need_policy_tensors {
            let (k_last, v_last) = last_self_kv
                .expect("RetaimNetV7 requires n_layers >= 1 with self-attention on the last block");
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
            Some(
                ptr_ctx_raw
                    + linear_3d(
                        &self.ptr_ctx_o,
                        (p_out * p_gate).reshape([bsz, PTR_CTX_LEN, d]),
                        split_k,
                    ),
            )
        } else {
            None
        };

        // Pooled context `[core_out[:, 29, :], masked_live_core_mean, g_proj] -> D`
        let cls_tok = core
            .clone()
            .slice([0..bsz, GLOBAL_CLS_TOK_IDX..(GLOBAL_CLS_TOK_IDX + 1), 0..d])
            .reshape([bsz, d]);
        let core_mean = masked_live_core_mean(core.clone(), core_live);
        let ctx = silu(fast_rms_norm(
            linear_2d(
                &self.ctx_fc,
                Tensor::cat(vec![cls_tok, core_mean, g_proj], 1),
                split_k,
            ),
            pure_f16_infer,
        ));

        if need_policy_tensors {
            (ctx, Some(core), ptr_ctx, hand_bank_oh, mode_probs)
        } else {
            (ctx, None, None, None, mode_probs)
        }
    }

    #[inline]
    fn apply_actor_h3(&self, mut x: Tensor<2>) -> Tensor<2> {
        if self.actor_h3.is_empty() {
            return x;
        }
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        for blk in &self.actor_h3 {
            x = blk.forward(x, split_k, pure_f16_infer);
        }
        x
    }

    #[inline]
    fn policy_from_backbone(
        &self,
        ctx_h3: &Tensor<2>,
        core_out: &Tensor<3>,
        ptr_ctx: &Tensor<3>,
        hand_bank_oh: Tensor<3>,
        action_mask: Tensor<2>,
    ) -> Tensor<2> {
        let [bsz, d] = ctx_h3.dims();
        let w_dtype = self.weight_float_dtype();
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);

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
        let active_skills_all = core_out.clone().slice([
            0..bsz,
            ACTIVE_SKILLS_TOK_START..(ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN),
            0..d,
        ]);
        let my_supports = core_out.clone().slice([
            0..bsz,
            MY_SUPPORTS_TOK_START..(MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN),
            0..d,
        ]);
        let opp_summons = core_out.clone().slice([
            0..bsz,
            OPP_SUMMONS_TOK_START..(OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN),
            0..d,
        ]);
        let select_cands = ptr_ctx.clone().slice([
            0..bsz,
            SELECT_CANDS_CTX_START..(SELECT_CANDS_CTX_START + SELECT_CANDS_LEN),
            0..d,
        ]);
        let my_summons = ptr_ctx.clone().slice([
            0..bsz,
            MY_SUMMONS_CTX_START..(MY_SUMMONS_CTX_START + MY_SUMMONS_LEN),
            0..d,
        ]);

        let sw_logits =
            linear_3d(&self.ptr_switch, my_chars.clone(), split_k).reshape([bsz, MY_CHARS_LEN]);
        let skill_all = linear_3d(&self.ptr_skill, active_skills_all, split_k)
            .reshape([bsz, ACTIVE_SKILLS_ALL_LEN]);
        let skill_logits = skill_all.clone().slice([0..bsz, 0..INNATE_SKILLS_LEN]);
        let tech_logit = skill_all.slice([0..bsz, INNATE_SKILLS_LEN..ACTIVE_SKILLS_ALL_LEN]);

        let hand_scalars = linear_3d(&self.ptr_hand_scalars, my_hands.clone(), split_k);
        let play_notarget = hand_scalars.clone().slice([0..bsz, 0..MY_HANDS_LEN, 0..1]);
        let tune_logits = hand_scalars
            .slice([0..bsz, 0..MY_HANDS_LEN, 1..2])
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
        let play_logits = Tensor::cat(vec![play_notarget, target_scores], 2)
            .reshape([bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD]);

        let head_meta = linear_2d(&self.head_meta, ctx_h3.clone(), split_k);
        let declare_end_logit = head_meta.clone().slice([0..bsz, 0..1]);

        let mull_hand = my_hands.slice([0..bsz, 0..MULLIGAN_HAND_LEN, 0..d]);
        let mull_w =
            linear_3d(&self.ptr_mulligan, mull_hand, split_k).reshape([bsz, MULLIGAN_HAND_LEN]);
        let mull_bits = if self.mulligan_bits.dtype() != DType::from(w_dtype) {
            self.mulligan_bits.clone().cast(w_dtype)
        } else {
            self.mulligan_bits.clone()
        };
        let mulligan_logits = mull_w.matmul(mull_bits) + head_meta.clone().slice([0..bsz, 1..2]);
        let reroll_logits = head_meta.clone().slice([0..bsz, 2..18]);

        let sel_q =
            linear_2d(&self.ptr_select_q, ctx_h3.clone(), split_k).reshape([bsz, 1, PTR_DIM]);
        let sel_k = linear_3d(&self.ptr_select_k, select_cands, split_k);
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
        let action_mask = cast_f32(action_mask);
        let penalty = action_mask.sub_scalar(1.0f32).mul_scalar(1e9f32);
        log_softmax(logits + penalty, 1)
    }

    #[inline]
    fn oracle_critic_hidden(&self, ctx: Tensor<2>, priv_vec: Tensor<2>) -> (Tensor<2>, SplitKMode) {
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
        let mut v_h = silu(fast_rms_norm(
            linear_2d(&self.critic_fc1, critic_in, split_k),
            pure_f16_infer,
        ));
        for blk in &self.critic_h3 {
            v_h = blk.forward(v_h, split_k, pure_f16_infer);
        }
        (v_h, split_k)
    }

    #[inline]
    fn oracle_heads_from_ctx_and_priv(
        &self,
        ctx: Tensor<2>,
        priv_vec: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (v_h, split_k) = self.oracle_critic_hidden(ctx, priv_vec);
        let v_oracle_logits = cast_f32(linear_2d(&self.critic_hl, v_h.clone(), split_k));
        let oracle_win_logit =
            cast_f32(linear_2d(&self.critic_win, v_h, split_k).squeeze_dim::<1>(1));
        (v_oracle_logits, oracle_win_logit)
    }

    #[inline]
    fn oracle_win_logit_only(&self, ctx: Tensor<2>, priv_vec: Tensor<2>) -> Tensor<1> {
        let (v_h, split_k) = self.oracle_critic_hidden(ctx, priv_vec);
        cast_f32(linear_2d(&self.critic_win, v_h, split_k).squeeze_dim::<1>(1))
    }

    #[inline]
    fn pwin_logit_from_ctx_h3(&self, ctx_h3: Tensor<2>) -> Tensor<1> {
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let h = silu(fast_rms_norm(
            linear_2d(&self.pwin_fc1, ctx_h3, split_k),
            pure_f16_infer,
        ));
        cast_f32(linear_2d(&self.pwin_fc2, h, split_k).squeeze_dim::<1>(1))
    }

    #[inline]
    fn belief_from_ctx_h3(&self, ctx_h3: Tensor<2>) -> Tensor<2> {
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);
        let h = silu(fast_rms_norm(
            linear_2d(&self.belief_fc1, ctx_h3, split_k),
            pure_f16_infer,
        ));
        cast_f32(linear_2d(&self.belief_fc2, h, split_k))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn forward_policy(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx.clone());
        let log_probs = self.policy_from_backbone(
            &ctx_h3,
            core_out.as_ref().unwrap(),
            ptr_ctx.as_ref().unwrap(),
            hand_bank_oh.unwrap(),
            action_mask,
        );
        (log_probs, ctx)
    }

    pub fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx);
        let log_probs = self.policy_from_backbone(
            &ctx_h3,
            core_out.as_ref().unwrap(),
            ptr_ctx.as_ref().unwrap(),
            hand_bank_oh.unwrap(),
            action_mask,
        );
        let p_win_prob = sigmoid(self.pwin_logit_from_ctx_h3(ctx_h3));
        let value = p_win_prob.mul_scalar(2.0f32).sub_scalar(1.0f32);
        (log_probs, value)
    }

    pub fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx);
        let log_probs = self.policy_from_backbone(
            &ctx_h3,
            core_out.as_ref().unwrap(),
            ptr_ctx.as_ref().unwrap(),
            hand_bank_oh.unwrap(),
            action_mask,
        );
        let p_win_prob = sigmoid(self.pwin_logit_from_ctx_h3(ctx_h3.clone()));
        let value = p_win_prob.mul_scalar(2.0f32).sub_scalar(1.0f32);
        let belief = self.belief_from_ctx_h3(ctx_h3);
        (log_probs, value, belief)
    }

    pub fn forward_search_with_oracle(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true);
        let ctx_h3 = self.apply_actor_h3(ctx.clone());
        let log_probs = self.policy_from_backbone(
            &ctx_h3,
            core_out.as_ref().unwrap(),
            ptr_ctx.as_ref().unwrap(),
            hand_bank_oh.unwrap(),
            action_mask,
        );
        let p_win_prob = sigmoid(self.pwin_logit_from_ctx_h3(ctx_h3));
        let p_win_val = p_win_prob.mul_scalar(2.0f32).sub_scalar(1.0f32);
        let oracle_win_prob = sigmoid(self.oracle_win_logit_only(ctx, critic_priv));
        let oracle_win_val = oracle_win_prob.mul_scalar(2.0f32).sub_scalar(1.0f32);
        (log_probs, p_win_val, oracle_win_val)
    }

    #[allow(dead_code)]
    pub fn forward_all(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> ForwardAllOut {
        self.forward_all_with_modes(
            actor_obs,
            token_ids,
            char_equip_ids,
            critic_priv,
            action_mask,
        )
        .0
    }

    pub fn forward_all_with_modes(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (ForwardAllOut, Option<Tensor<2>>) {
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);

        let (ctx, core_out, ptr_ctx, hand_bank_oh, mode_probs) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true);
        let core_out = core_out.unwrap();
        let ptr_ctx = ptr_ctx.unwrap();
        let ctx_h3 = self.apply_actor_h3(ctx.clone());
        let log_probs = self.policy_from_backbone(
            &ctx_h3,
            &core_out,
            &ptr_ctx,
            hand_bank_oh.unwrap(),
            action_mask,
        );
        let (v_oracle_logits, oracle_win_logit) =
            self.oracle_heads_from_ctx_and_priv(ctx.clone(), critic_priv);
        let p_win_logit = self.pwin_logit_from_ctx_h3(ctx_h3.clone());
        let belief_pred = self.belief_from_ctx_h3(ctx_h3);

        let [bsz, d] = ctx.dims();
        let aux_eor_hp =
            cast_f32(linear_2d(&self.aux_eor_hp, ctx.clone(), split_k).squeeze_dim::<1>(1));
        let aux_eor_ko = cast_f32(linear_2d(&self.aux_eor_ko, ctx, split_k));
        let chars_core = core_out.slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]);
        let aux_char_surv = cast_f32(
            linear_3d(&self.aux_char_surv, chars_core, split_k).reshape([bsz, TOTAL_CHARS_LEN]),
        );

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
        )
    }
}

impl BurnSearchModel for RetaimNetV7 {
    #[inline]
    fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        RetaimNetV7::forward_search(self, actor_obs, token_ids, char_equip_ids, action_mask)
    }

    #[inline]
    fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        RetaimNetV7::forward_search_with_belief(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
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
        RetaimNetV7::forward_search_with_oracle(
            self,
            actor_obs,
            token_ids,
            char_equip_ids,
            critic_priv,
            action_mask,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::store::{BurnToPyTorchAdapter, ModuleSnapshot, SafetensorsStore};
    use retaim_core::action::ACTION_SPACE_SIZE;
    use retaim_core::encoder::{ACTOR_OBS_DIM, OPP_DECK_TOK_IDX, SELECT_CANDS_TOK_START};

    fn make_v7_test_batch(
        device: &Device,
        bsz: usize,
    ) -> (
        Tensor<2>,
        Tensor<2, Int>,
        Tensor<2, Int>,
        Tensor<2>,
        Tensor<2>,
        Vec<f32>,
    ) {
        let mut obs_vec = vec![0.0f32; bsz * ACTOR_OBS_DIM];
        let mut tok_vec = vec![0i32; bsz * NUM_ENTITY_TOKENS];
        let mut eq_vec = vec![0i32; bsz * CHAR_EQUIP_SLOTS];
        let mut priv_vec = vec![0.0f32; bsz * PRIVILEGED_DIM];
        let mut mask_vec = vec![0.0f32; bsz * ACTION_SPACE_SIZE];

        for b in 0..bsz {
            let g_base = b * ACTOR_OBS_DIM;
            for i in 0..GLOBAL_FEAT_DIM {
                obs_vec[g_base + i] = ((b * 7 + i) as f32 * 0.13).sin() * 0.5;
            }
            for t in 0..NUM_ENTITY_TOKENS {
                let row_base = g_base + GLOBAL_FEAT_DIM + t * TOKEN_FEAT_DIM;
                let present = t < 29 || t == OPP_DECK_TOK_IDX || t == SELECT_CANDS_TOK_START;
                obs_vec[row_base] = if present { 1.0 } else { 0.0 };
                if present {
                    obs_vec[row_base + 1] = ((t + b) as f32 * 0.19).cos() * 0.4;
                }
                tok_vec[b * NUM_ENTITY_TOKENS + t] = match t {
                    0..=5 => 1 + ((t + b) % 10) as i32,
                    6..=15 => 200 + ((t + b * 3) % 50) as i32,
                    16..=20 => 1600 + ((t + b) % 40) as i32,
                    OPP_DECK_TOK_IDX => 0,
                    _ if present => 200 + (t % 30) as i32,
                    _ => 0,
                };
            }
            for bank in 0..5usize {
                let row_base =
                    g_base + GLOBAL_FEAT_DIM + (MY_HANDS_TOK_START + bank) * TOKEN_FEAT_DIM;
                obs_vec[row_base + HAND_BANK_FEAT_START + bank] = 1.0;
            }
            eq_vec[b * CHAR_EQUIP_SLOTS] = 205;
            eq_vec[b * CHAR_EQUIP_SLOTS + 3] = 212;
            eq_vec[b * CHAR_EQUIP_SLOTS + 5] = 230;
            for i in 0..PRIVILEGED_DIM {
                priv_vec[b * PRIVILEGED_DIM + i] = ((b * 11 + i) as f32 * 0.17).sin() * 0.25;
            }
            let m_base = b * ACTION_SPACE_SIZE;
            for &idx in &[0, 3, 7, 8, 12, 18, 24, 30, 57, 67, 68, 75, 100, 116, 121] {
                mask_vec[m_base + idx] = 1.0;
            }
        }

        let obs_t =
            Tensor::<1>::from_data(obs_vec.as_slice(), device).reshape([bsz, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(tok_vec.as_slice(), device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let eq_t =
            Tensor::<1, Int>::from_data(eq_vec.as_slice(), device).reshape([bsz, CHAR_EQUIP_SLOTS]);
        let priv_t =
            Tensor::<1>::from_data(priv_vec.as_slice(), device).reshape([bsz, PRIVILEGED_DIM]);
        let msk_t =
            Tensor::<1>::from_data(mask_vec.as_slice(), device).reshape([bsz, ACTION_SPACE_SIZE]);
        (obs_t, tok_t, eq_t, priv_t, msk_t, mask_vec)
    }

    #[test]
    fn v7_locked_forward_all_and_search_heads_consistent() {
        let device = Device::default();
        let bsz = 2usize;
        let (obs_t, tok_t, eq_t, priv_t, msk_t, mask_vec) = make_v7_test_batch(&device, bsz);

        for use_relu_sq in [true, false] {
            let model = RetaimNetV7Config::new()
                .with_d_model(32)
                .with_n_heads(4)
                .with_n_layers(3)
                .with_use_relu_sq(use_relu_sq)
                .with_r0_d_model(32)
                .with_r0_n_heads(4)
                .with_r0_n_layers(2)
                .init(&device);

            let (out, mode_probs) = model.forward_all_with_modes(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone(),
                msk_t.clone(),
            );
            assert_eq!(out.log_probs.dims(), [bsz, ACTION_SPACE_SIZE]);
            assert_eq!(out.v_oracle_logits.dims(), [bsz, HL_NUM_BINS]);
            assert_eq!(out.oracle_win_logit.dims(), [bsz]);
            assert_eq!(out.p_win_logit.dims(), [bsz]);
            assert_eq!(out.belief_pred.dims(), [bsz, PRIVILEGED_DIM]);
            assert_eq!(out.aux_eor_hp.dims(), [bsz]);
            assert_eq!(out.aux_eor_ko.dims(), [bsz, 2]);
            assert_eq!(out.aux_char_surv.dims(), [bsz, 6]);

            let mp = mode_probs.expect("ADT mode_probs must be present");
            assert_eq!(mp.dims(), [bsz, ADT_NUM_MODES]);
            let mp_vec: Vec<f32> = mp.into_data().try_to_vec().unwrap();
            for b in 0..bsz {
                let s: f32 = mp_vec[b * ADT_NUM_MODES..(b + 1) * ADT_NUM_MODES]
                    .iter()
                    .sum();
                assert!((s - 1.0).abs() < 1e-5, "mode_probs row sum={s}");
            }

            let lp_vec: Vec<f32> = out.log_probs.clone().into_data().try_to_vec().unwrap();
            for b in 0..bsz {
                let mut prob_sum = 0.0f32;
                for a in 0..ACTION_SPACE_SIZE {
                    let lp = lp_vec[b * ACTION_SPACE_SIZE + a];
                    assert!(lp.is_finite(), "non-finite log_prob at ({b}, {a})");
                    if mask_vec[b * ACTION_SPACE_SIZE + a] > 0.5 {
                        prob_sum += lp.exp();
                    } else {
                        assert!(lp < -1e6, "illegal action ({b}, {a}) not masked: {lp}");
                    }
                }
                assert!((prob_sum - 1.0).abs() < 1e-4, "prob sum={prob_sum}");
            }

            let (s_lp, s_val) =
                model.forward_search(obs_t.clone(), tok_t.clone(), eq_t.clone(), msk_t.clone());
            let (sb_lp, sb_val, sb_bel) = model.forward_search_with_belief(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                msk_t.clone(),
            );
            let (so_lp, so_pwin, so_owin) = model.forward_search_with_oracle(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone(),
                msk_t.clone(),
            );
            let (p_lp, p_ctx) =
                model.forward_policy(obs_t.clone(), tok_t.clone(), eq_t.clone(), msk_t.clone());
            assert_eq!(p_ctx.dims(), [bsz, 32]);
            assert_eq!(sb_bel.dims(), [bsz, PRIVILEGED_DIM]);

            for lp_other in [s_lp, sb_lp, so_lp, p_lp] {
                let ov: Vec<f32> = lp_other.into_data().try_to_vec().unwrap();
                for (a, b) in lp_vec.iter().zip(ov.iter()) {
                    assert!((a - b).abs() < 1e-5, "log_prob mismatch: {a} vs {b}");
                }
            }
            let pwin_exp: Vec<f32> = sigmoid(out.p_win_logit)
                .mul_scalar(2.0)
                .sub_scalar(1.0)
                .into_data()
                .try_to_vec()
                .unwrap();
            let owin_exp: Vec<f32> = sigmoid(out.oracle_win_logit)
                .mul_scalar(2.0)
                .sub_scalar(1.0)
                .into_data()
                .try_to_vec()
                .unwrap();
            for val_t in [s_val, sb_val, so_pwin] {
                let vv: Vec<f32> = val_t.into_data().try_to_vec().unwrap();
                for (a, b) in pwin_exp.iter().zip(vv.iter()) {
                    assert!((a - b).abs() < 1e-5, "p_win value mismatch: {a} vs {b}");
                }
            }
            let ov: Vec<f32> = so_owin.into_data().try_to_vec().unwrap();
            for (a, b) in owin_exp.iter().zip(ov.iter()) {
                assert!((a - b).abs() < 1e-5, "oracle_win mismatch: {a} vs {b}");
            }

            // FP16 cast stays finite
            let f16_net = model.cast_float_dtype(FloatDType::F16);
            let (lp16, v16, o16) = f16_net.forward_search_with_oracle(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone(),
                msk_t.clone(),
            );
            assert!(
                lp16.into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
            assert!(
                v16.into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
            );
            assert!(
                o16.into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
            );
        }
    }

    #[test]
    fn v7_safetensors_roundtrip_and_fail_closed_validation() {
        let device = Device::default();
        let cfg = RetaimNetV7Config::new()
            .with_d_model(32)
            .with_n_heads(4)
            .with_n_layers(3)
            .with_use_relu_sq(true)
            .with_r0_d_model(32)
            .with_r0_n_heads(4)
            .with_r0_n_layers(2);
        let src = cfg.init(&device);

        let expected_hash = format!("{VOCAB_HASH:#018x}");
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let ok_path = std::env::temp_dir().join(format!("retaim_v7_ok_{ts}.safetensors"));
        let bad_sdpa_path =
            std::env::temp_dir().join(format!("retaim_v7_bad_sdpa_{ts}.safetensors"));
        let bad_evo_path = std::env::temp_dir().join(format!("retaim_v7_bad_evo_{ts}.safetensors"));

        let add_base_meta = |s: SafetensorsStore| {
            s.overwrite(true)
                .with_to_adapter(BurnToPyTorchAdapter)
                .metadata("arch", ARCH_V7_NAME)
                .metadata("vocab_hash", &expected_hash)
                .metadata("dims", SAFETENSORS_DIMS_STR)
                .metadata("d_model", "32")
                .metadata("n_heads", "4")
                .metadata("n_layers", "3")
                .metadata("use_relu_sq", "true")
                .metadata("ffn_mult", "2")
                .metadata("actor_h3_blocks", "0")
                .metadata("critic_h3_blocks", "1")
                .metadata("use_sheaf_bus", "true")
                .metadata("use_r0_hypernet", "true")
                .metadata("use_adt_modes", "true")
                .metadata("use_structured_heads", "true")
                .metadata("bus_channels", "32")
                .metadata("r0_d_model", "32")
                .metadata("r0_n_heads", "4")
                .metadata("r0_n_layers", "2")
                .metadata("adt_num_modes", "4")
        };

        let mut store_ok = add_base_meta(SafetensorsStore::from_file(&ok_path))
            .metadata("use_sheaf_sdpa", "false")
            .metadata("use_mini_evoformer", "false");
        src.save_into(&mut store_ok)
            .expect("save ok v7 safetensors");

        let dst = cfg
            .init(&device)
            .load_safetensors(ok_path.to_str().unwrap(), FloatDType::F32)
            .expect("load ok v7 safetensors");

        let (obs, tok, eq, _, msk, _) = make_v7_test_batch(&device, 2);
        let (lp_a, v_a, b_a) =
            src.forward_search_with_belief(obs.clone(), tok.clone(), eq.clone(), msk.clone());
        let (lp_b, v_b, b_b) = dst.forward_search_with_belief(obs, tok, eq, msk);
        let va: Vec<f32> = lp_a.into_data().try_to_vec().unwrap();
        let vb: Vec<f32> = lp_b.into_data().try_to_vec().unwrap();
        assert!(va.iter().zip(vb.iter()).all(|(a, b)| (a - b).abs() < 1e-5));
        let wa: Vec<f32> = v_a.into_data().try_to_vec().unwrap();
        let wb: Vec<f32> = v_b.into_data().try_to_vec().unwrap();
        assert!(wa.iter().zip(wb.iter()).all(|(a, b)| (a - b).abs() < 1e-5));
        let ba: Vec<f32> = b_a.into_data().try_to_vec().unwrap();
        let bb: Vec<f32> = b_b.into_data().try_to_vec().unwrap();
        assert!(ba.iter().zip(bb.iter()).all(|(a, b)| (a - b).abs() < 1e-5));

        // Fail-closed on use_sheaf_sdpa=true
        let mut store_sdpa = add_base_meta(SafetensorsStore::from_file(&bad_sdpa_path))
            .metadata("use_sheaf_sdpa", "true")
            .metadata("use_mini_evoformer", "false");
        src.save_into(&mut store_sdpa)
            .expect("save bad sdpa v7 safetensors");
        let err_sdpa = cfg
            .init(&device)
            .load_safetensors(bad_sdpa_path.to_str().unwrap(), FloatDType::F32)
            .unwrap_err();
        assert!(
            err_sdpa.contains("use_sheaf_sdpa=true"),
            "unexpected error: {err_sdpa}"
        );

        // Fail-closed on use_mini_evoformer=true
        let mut store_evo = add_base_meta(SafetensorsStore::from_file(&bad_evo_path))
            .metadata("use_sheaf_sdpa", "false")
            .metadata("use_mini_evoformer", "true");
        src.save_into(&mut store_evo)
            .expect("save bad evo v7 safetensors");
        let err_evo = cfg
            .init(&device)
            .load_safetensors(bad_evo_path.to_str().unwrap(), FloatDType::F32)
            .unwrap_err();
        assert!(
            err_evo.contains("use_mini_evoformer=true"),
            "unexpected error: {err_evo}"
        );

        let _ = std::fs::remove_file(&ok_path);
        let _ = std::fs::remove_file(&bad_sdpa_path);
        let _ = std::fs::remove_file(&bad_evo_path);
    }

    #[test]
    fn loaded_model_auto_dispatches_v6_and_v7_safetensors() {
        use crate::checkpoint::try_load_meta_net_cfg;
        use crate::inference::try_load_checkpoint_on_device;
        use crate::model::RetaimNetConfig;
        use retaim_env::ARCH_NAME;

        let device = Device::default();
        let expected_hash = format!("{VOCAB_HASH:#018x}");
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let v6_path = std::env::temp_dir().join(format!("retaim_auto_v6_{ts}.safetensors"));
        let v7_path = std::env::temp_dir().join(format!("retaim_auto_v7_{ts}.safetensors"));

        let v6_cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(4)
            .with_n_layers(2)
            .with_use_relu_sq(true);
        let v6_src = v6_cfg.init(&device);
        let mut s6 = SafetensorsStore::from_file(&v6_path)
            .overwrite(true)
            .with_to_adapter(BurnToPyTorchAdapter)
            .metadata("arch", ARCH_NAME)
            .metadata("vocab_hash", &expected_hash)
            .metadata("dims", SAFETENSORS_DIMS_STR)
            .metadata("d_model", "32")
            .metadata("n_heads", "4")
            .metadata("n_layers", "2")
            .metadata("use_relu_sq", "true")
            .metadata("ffn_mult", "2")
            .metadata("actor_h3_blocks", "0")
            .metadata("critic_h3_blocks", "1");
        v6_src.save_into(&mut s6).expect("save v6");

        let v7_cfg = RetaimNetV7Config::new()
            .with_d_model(32)
            .with_n_heads(4)
            .with_n_layers(3)
            .with_use_relu_sq(true)
            .with_r0_d_model(32)
            .with_r0_n_heads(4)
            .with_r0_n_layers(2);
        let v7_src = v7_cfg.init(&device);
        let mut s7 = SafetensorsStore::from_file(&v7_path)
            .overwrite(true)
            .with_to_adapter(BurnToPyTorchAdapter)
            .metadata("arch", ARCH_V7_NAME)
            .metadata("vocab_hash", &expected_hash)
            .metadata("dims", SAFETENSORS_DIMS_STR)
            .metadata("d_model", "32")
            .metadata("n_heads", "4")
            .metadata("n_layers", "3")
            .metadata("use_relu_sq", "true")
            .metadata("ffn_mult", "2")
            .metadata("actor_h3_blocks", "0")
            .metadata("critic_h3_blocks", "1")
            .metadata("use_sheaf_bus", "true")
            .metadata("use_r0_hypernet", "true")
            .metadata("use_sheaf_sdpa", "false")
            .metadata("use_mini_evoformer", "false")
            .metadata("use_adt_modes", "true")
            .metadata("use_structured_heads", "true")
            .metadata("bus_channels", "32")
            .metadata("r0_d_model", "32")
            .metadata("r0_n_heads", "4")
            .metadata("r0_n_layers", "2")
            .metadata("adt_num_modes", "4");
        v7_src.save_into(&mut s7).expect("save v7");

        let meta6 = try_load_meta_net_cfg(v6_path.to_str().unwrap())
            .unwrap()
            .expect("v6 meta");
        assert!(meta6.v7.is_none());
        let m6 = try_load_checkpoint_on_device(
            v6_path.to_str().unwrap(),
            32,
            4,
            2,
            true,
            Some("f32"),
            &device,
        )
        .expect("load v6");
        assert_eq!(m6.arch_label(), "v6");

        let meta7 = try_load_meta_net_cfg(v7_path.to_str().unwrap())
            .unwrap()
            .expect("v7 meta");
        assert!(meta7.v7.is_some());
        let m7 = try_load_checkpoint_on_device(
            v7_path.to_str().unwrap(),
            32,
            4,
            3,
            true,
            Some("f32"),
            &device,
        )
        .expect("load v7");
        assert_eq!(m7.arch_label(), "v7");

        let _ = std::fs::remove_file(&v6_path);
        let _ = std::fs::remove_file(&v7_path);
    }
}
