// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v6.0-final Pure-Rust `Alt-A1-Fixed + Qwen Gate + configurable ffn_mult / H3 + g132`
// Hybrid Transformer Actor-Critic (`RetaimNet`):
// - GPU-only non-Param constant buffers (`dense_to_vocab [5400]`, frozen `static_sem [8192, 64]`,
//   `hl_bin_centers [31]`, `mulligan_bits [5, 32]`) migrated with `to_device`/`valid`/`train` and
//   excluded from optimizer state and checkpoints.
// - Remaps dense CPU IDs (`0..5400`) on GPU to append-only `VOCAB_SIZE = 8192`, fuses trainable
//   `id_emb (32)` + frozen `static_sem (64)` + token numerics `(24)` -> `token_fc (120 -> d)`,
//   plus 24 character equipment sidecar slots (`id_emb+slot (32)` + `static_sem (64)` ->
//   `char_equip_fc (96 -> d)`) into tokens `[0..6]`.
// - `L` `Alt-A1-Fixed` `HybridBlock` layers on Core 32 (`L=6`: `L0[C+S+F] -> L1[F] -> L2[S+F]
//   -> L3[C+F] -> L4[F] -> L5[S+F]`): Pre-RMSNorm 32x64 cross-attention into pre-normalized
//   Context 64 (shared projected `cross_kv`, masked padding), Pre-RMSNorm 32x32 self-attention
//   (pre-swap QK-Norm), Qwen per-head post-SDPA sigmoid gates (`self_gate`, `cross_gate`), and
//   Core-only FFN (`SwiGLU` `d_ff=2d` or ungated `ReLU²` `d_ff=d*ffn_mult`, default `ffn_mult=2`).
// - Reused-KV `[9]x32` pointer cross-attention (`ptr_ctx_q`, `ptr_ctx_gate`, `ptr_ctx_o`) updating
//   `select_cands[0..5]` and `my_summons[5..9]` against the last self-attention layer's `(K, V)`.
// - `ctx_fc` pools `[cls_tok, masked_live_core_mean, g_proj]` excluding empty pad tokens
//   (`t_feat[:, :31, 0] < 0.5`) and `REGISTER_TOK_IDX` (`31`), guarding divisor with `clamp_min(1.0)`.
// - Configurable `H3` post-pooling residual trunks: `actor_h3_blocks` (default `0`, identity)
//   Pre-RMSNorm `ResReLU²` blocks (`actor_h3`) feeding `p_win`, `head_meta`, `ptr_select_q`, and
//   `belief` (with `rms_norm` on `belief_fc1`); `critic_h3_blocks` (default `1`) Pre-RMSNorm
//   `ResReLU²` blocks (`critic_h3`) on `critic_fc1(cat(ctx, priv))` feeding `critic_hl` and `critic_win`.
// - Exact `122`-action head: Switch `[0..3]`, innate skills `[3..7]`, 5-bank Card x Target Pointer
//   `[7..57]`, Tuning `[57..67]`, DeclareEnd `[67]`, additive factorized Mulligan `[68..100]`,
//   RerollPreset `[100..116]`, SelectCard Pointer `[116..121]`, Technique `[121]`.
// - HL-Gauss 31-bin Asymmetric Oracle Critic + oracle win logit, decoupled public win head
//   (`p_win_logit`), 64-dim belief head, and EOR auxiliary heads (`aux_eor_hp`, `aux_eor_ko`,
//   `aux_char_surv`, evaluated only in `forward_all`).

use std::any::Any;

use burn::config::Config;
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};
use burn::tensor::{
    DType, FloatDType,
    activation::{log_softmax, relu, sigmoid, silu, softmax},
};
use retaim_core::action::{ACTION_SPACE_SIZE, NUM_REROLL_PRESETS, PLAY_TARGETS_PER_CARD};
use retaim_core::encoder::{
    ACTIVE_SKILLS_TOK_START, ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS,
    DENSE_VOCAB_SIZE, GLOBAL_CLS_TOK_IDX, GLOBAL_FEAT_DIM, HAND_BANK_FEAT_END,
    HAND_BANK_FEAT_START, MY_CHARS_TOK_START, MY_HANDS_TOK_START, MY_SUMMONS_TOK_START,
    MY_SUPPORTS_TOK_START, NUM_ENTITY_TOKENS, OPP_CHARS_TOK_START, OPP_SUMMONS_TOK_START,
    PRIVILEGED_DIM, REGISTER_TOK_IDX, SELECT_CANDS_TOK_START, STATIC_SEM_DIM, TOKEN_FEAT_DIM,
    VOCAB_SIZE, build_dense_to_vocab_lut, build_static_sem_table,
};
use retaim_core::v2::generated::vocab::VOCAB_HASH;
use retaim_env::ARCH_NAME;
pub use retaim_env::rl_targets::{HL_NUM_BINS, HL_VMAX, HL_VMIN};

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
const EMB_DIM: usize = 32;
const TOKEN_IN_DIM: usize = TOKEN_FEAT_DIM + EMB_DIM + STATIC_SEM_DIM;
const CHAR_EQUIP_IN_DIM: usize = EMB_DIM + STATIC_SEM_DIM;
const PTR_DIM: usize = 32;
const PTR_CTX_LEN: usize = SELECT_CANDS_LEN + MY_SUMMONS_LEN; // 9
const PTR_BANKS: usize = HAND_BANK_FEAT_END - HAND_BANK_FEAT_START;
const PTR_TARGET_SLOTS: usize = PLAY_TARGETS_PER_CARD - 1;
const HEAD_META_DIM: usize = 1 + 1 + NUM_REROLL_PRESETS + SELECT_CANDS_LEN; // 23

const MY_SUMMONS_CTX_START: usize = MY_SUMMONS_TOK_START - CORE_TOKENS;
const SELECT_CANDS_CTX_START: usize = SELECT_CANDS_TOK_START - CORE_TOKENS;

const _: () = assert!(GLOBAL_FEAT_DIM == 132);
const _: () = assert!(ACTOR_OBS_DIM == 2436);
const _: () = assert!(STATIC_SEM_DIM == 64);
const _: () = assert!(REGISTER_TOK_IDX + 1 == CORE_TOKENS);
const _: () = assert!(MY_SUMMONS_TOK_START >= CORE_TOKENS);
const _: () = assert!(SELECT_CANDS_TOK_START == CORE_TOKENS);
const _: () = assert!(SELECT_CANDS_CTX_START == 0);
const _: () = assert!(MY_SUMMONS_CTX_START == SELECT_CANDS_LEN);
const _: () = assert!(PTR_CTX_LEN == 9);
const _: () = assert!(PTR_BANKS == 5);
const _: () = assert!(PTR_TARGET_SLOTS == 4);
const _: () = assert!(
    MY_CHARS_LEN + 1 + OPP_CHARS_LEN + 1 + MY_SUPPORTS_LEN + MY_SUMMONS_LEN + OPP_SUMMONS_LEN
        == PTR_BANKS * PTR_TARGET_SLOTS
);
const _: () = assert!(TOKEN_IN_DIM == 120);
const _: () = assert!(CHAR_EQUIP_IN_DIM == 96);
const _: () = assert!(HEAD_META_DIM == 23);
const _: () = assert!(ACTION_SPACE_SIZE == 122);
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

/// Masked mean over Core tokens `[0..REGISTER_TOK_IDX]`, excluding empty pad tokens
/// (`t_feat[:, :31, 0] < 0.5`) AND `REGISTER_TOK_IDX` (`31`), guarding the divisor with `clamp_min(1.0)`.
#[inline]
fn masked_live_core_mean(core: Tensor<3>, core_live: Tensor<3>) -> Tensor<2> {
    let [bsz, _, d] = core.dims();
    let core_live_sum = (core.slice([0..bsz, 0..REGISTER_TOK_IDX, 0..d]) * core_live.clone())
        .sum_dim(1)
        .reshape([bsz, d]);
    let core_live_denom = core_live.sum_dim(1).reshape([bsz, 1]).clamp_min(1.0);
    core_live_sum / core_live_denom
}

/// Expected tensor-shape contract stored in `.safetensors` `__metadata__["dims"]`.
pub const SAFETENSORS_DIMS_STR: &str = "2436,96,24,122,64,64";

/// `Alt-A1-Fixed` layer schedule returning `(has_cross, has_self)` for block `layer` of `n_layers`.
///
/// For `L=6`: `L0[C+S+F] -> L1[F] -> L2[S+F] -> L3[C+F] -> L4[F] -> L5[S+F]`.
/// Always sets `has_self = true` on `layer == n_layers - 1` for reused-KV `ptr_ctx`.
#[inline]
pub fn layer_schedule(layer: usize, n_layers: usize) -> (bool, bool) {
    let is_mid_cross = n_layers >= 4 && layer == n_layers / 2;
    let has_cross = (layer == 0) || is_mid_cross;
    let has_self = (layer == 0)
        || (layer.is_multiple_of(2) && !is_mid_cross && (layer + 2 < n_layers))
        || (layer + 1 == n_layers);
    (has_cross, has_self)
}

/// Parsed `.safetensors` header JSON + byte offset where tensor payload begins.
pub struct SafetensorsHeader {
    pub json: serde_json::Value,
    pub data_start: u64,
}

/// Read the standard SafeTensors 8-byte LE header length and UTF-8 JSON header.
pub fn read_safetensors_header(path: &std::path::Path) -> Result<SafetensorsHeader, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("failed to open safetensors {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("failed to read safetensors header length: {e}"))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(format!("invalid safetensors header length: {header_len}"));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)
        .map_err(|e| format!("failed to read safetensors header bytes: {e}"))?;
    let json: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
    Ok(SafetensorsHeader {
        json,
        data_start: 8 + header_len,
    })
}

/// Extract string metadata map from a parsed `.safetensors` header.
pub fn safetensors_metadata(hdr: &SafetensorsHeader) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    if let Some(obj) = hdr.json.get("__metadata__").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_string());
            }
        }
    }
    map
}

/// Read a named tensor as `Vec<f32>` (supports `F32` and `BF16` dtypes) from a `.safetensors` file.
pub fn read_safetensors_tensor_f32(
    path: &std::path::Path,
    hdr: &SafetensorsHeader,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let entry = hdr
        .json
        .get(name)
        .ok_or_else(|| format!("missing tensor `{name}` in {}", path.display()))?;
    let dtype = entry
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing dtype for `{name}`"))?;
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing shape for `{name}`"))?
        .iter()
        .map(|d| {
            d.as_u64()
                .ok_or_else(|| "invalid dim".to_string())
                .map(|x| x as usize)
        })
        .collect::<Result<_, _>>()?;
    let offsets = entry
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing data_offsets for `{name}`"))?;
    if offsets.len() != 2 {
        return Err(format!("invalid data_offsets for `{name}`"));
    }
    let start = offsets[0].as_u64().ok_or("invalid start offset")?;
    let end = offsets[1].as_u64().ok_or("invalid end offset")?;
    let byte_len = end
        .checked_sub(start)
        .ok_or_else(|| format!("inverted data_offsets for `{name}`"))? as usize;
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(hdr.data_start + start))
        .map_err(|e| format!("seek failed for `{name}`: {e}"))?;
    let mut bytes = vec![0u8; byte_len];
    f.read_exact(&mut bytes)
        .map_err(|e| format!("read failed for `{name}`: {e}"))?;
    let out = match dtype {
        "F32" => {
            if !byte_len.is_multiple_of(4) {
                return Err(format!("unaligned F32 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        }
        "BF16" => {
            if !byte_len.is_multiple_of(2) {
                return Err(format!("unaligned BF16 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect()
        }
        other => {
            return Err(format!(
                "unsupported dtype `{other}` for f32 tensor `{name}` (expected F32/BF16)"
            ));
        }
    };
    Ok((shape, out))
}

/// Read a named tensor as `Vec<i32>` (supports `I32` and `I64` dtypes) from a `.safetensors` file.
pub fn read_safetensors_tensor_i32(
    path: &std::path::Path,
    hdr: &SafetensorsHeader,
    name: &str,
) -> Result<(Vec<usize>, Vec<i32>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let entry = hdr
        .json
        .get(name)
        .ok_or_else(|| format!("missing tensor `{name}` in {}", path.display()))?;
    let dtype = entry
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing dtype for `{name}`"))?;
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing shape for `{name}`"))?
        .iter()
        .map(|d| {
            d.as_u64()
                .ok_or_else(|| "invalid dim".to_string())
                .map(|x| x as usize)
        })
        .collect::<Result<_, _>>()?;
    let offsets = entry
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing data_offsets for `{name}`"))?;
    if offsets.len() != 2 {
        return Err(format!("invalid data_offsets for `{name}`"));
    }
    let start = offsets[0].as_u64().ok_or("invalid start offset")?;
    let end = offsets[1].as_u64().ok_or("invalid end offset")?;
    let byte_len = end
        .checked_sub(start)
        .ok_or_else(|| format!("inverted data_offsets for `{name}`"))? as usize;
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(hdr.data_start + start))
        .map_err(|e| format!("seek failed for `{name}`: {e}"))?;
    let mut bytes = vec![0u8; byte_len];
    f.read_exact(&mut bytes)
        .map_err(|e| format!("read failed for `{name}`: {e}"))?;
    let out = match dtype {
        "I32" => {
            if !byte_len.is_multiple_of(4) {
                return Err(format!("unaligned I32 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        }
        "I64" => {
            if !byte_len.is_multiple_of(8) {
                return Err(format!("unaligned I64 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as i32)
                .collect()
        }
        other => {
            return Err(format!(
                "unsupported dtype `{other}` for i32 tensor `{name}` (expected I32/I64)"
            ));
        }
    };
    Ok((shape, out))
}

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
                .unwrap_or(512)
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
                .unwrap_or(2048)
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
                .unwrap_or(128)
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
fn cuda_split_k_2stage() -> bool {
    #[cfg(feature = "cuda")]
    {
        static TWO_STAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *TWO_STAGE.get_or_init(|| {
            std::env::var("RETAIM_CUDA_2STAGE")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

#[inline]
fn cuda_split_k_max_mb() -> usize {
    #[cfg(feature = "cuda")]
    {
        static MAX_MB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MAX_MB.get_or_init(|| {
            std::env::var("RETAIM_CUDA_SPLIT_K_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(256)
                .max(16)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        256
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
            // capped so intermediate dW `[g, d_in, d_out]` stays <= RETAIM_CUDA_SPLIT_K_MB MiB
            // (default 256 MiB, BF16/F16 = 2 bytes).
            let target_m = cuda_target_m();
            if target_m > 0 {
                let elem_bytes = 2usize;
                let max_bytes = cuda_split_k_max_mb() * 1024 * 1024;
                let max_vram_g = max_bytes / (d_in.max(1) * d_out.max(1) * elem_bytes).max(1);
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
        let w_dtype = tensor_float_dtype(&out);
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
fn pick_split_k_2stage(rows: usize, mode: SplitKMode, d_in: usize, d_out: usize) -> (usize, usize) {
    let g = pick_split_k(rows, mode, d_in, d_out);
    if !cuda_split_k_2stage() || mode != SplitKMode::Train || g < 16 || d_in * d_out < 1024 {
        return (1, g);
    }
    let elem_bytes = 2usize;
    let w_bytes = (d_in * d_out * elem_bytes).max(1);
    let max_outer_by_g = g / 4; // keep g_inner >= 4
    let max_outer_by_l2 = (4 * 1024 * 1024) / w_bytes;
    let max_outer = max_outer_by_g.min(max_outer_by_l2);
    if max_outer < 2 {
        return (1, g);
    }
    let mut g_outer = 1usize;
    while g_outer * 2 <= max_outer && (g_outer * d_in * d_out) / (8 * 256) < 192 {
        g_outer *= 2;
    }
    (g_outer, g / g_outer)
}

#[inline]
fn tensor_float_dtype<const D: usize>(t: &Tensor<D>) -> FloatDType {
    match t.dtype() {
        DType::F16 => FloatDType::F16,
        DType::BF16 => FloatDType::BF16,
        _ => FloatDType::F32,
    }
}

#[inline]
fn cast_f32<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    if t.dtype() != DType::F32 {
        t.cast(FloatDType::F32)
    } else {
        t
    }
}

#[inline]
fn split_k_matmul(
    x: Tensor<2>,
    w: Tensor<2>,
    g_outer: usize,
    g_inner: usize,
    d_in: usize,
    d_out: usize,
) -> Tensor<3> {
    let g = g_outer * g_inner;
    let rows = x.dims()[0];
    let m = rows / g;
    if g_outer > 1 {
        let w_dtype = tensor_float_dtype(&x);
        let ones = Tensor::<2>::ones([g_outer, 1], &x.device()).cast(w_dtype);
        let w4 = ones
            .matmul(w.reshape([1, d_in * d_out]))
            .reshape([g_outer, 1, d_in, d_out]);
        let x4 = x.reshape([g_outer, g_inner, m, d_in]);
        x4.matmul(w4).reshape([g, m, d_out])
    } else {
        x.reshape([g, m, d_in]).matmul(w.unsqueeze_dim::<3>(0))
    }
}

#[inline]
fn linear_2d(lin: &Linear, x: Tensor<2>, mode: SplitKMode) -> Tensor<2> {
    if mode != SplitKMode::Off {
        let [b, d_in] = x.dims();
        let d_out = lin.weight.dims()[1];
        let (g_outer, g_inner) = pick_split_k_2stage(b, mode, d_in, d_out);
        let g = g_outer * g_inner;
        if g > 1 {
            let mut out = split_k_matmul(x, lin.weight.val(), g_outer, g_inner, d_in, d_out);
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
        let (g_outer, g_inner) = pick_split_k_2stage(n, mode, d_in, d_out);
        let g = g_outer * g_inner;
        if g > 1 {
            let mut out = split_k_matmul(
                x.reshape([n, d_in]),
                lin.weight.val(),
                g_outer,
                g_inner,
                d_in,
                d_out,
            );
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
    let x2 = x.reshape([n, d_in]);
    if mode != SplitKMode::Off {
        let (g_outer, g_inner) = pick_split_k_2stage(n, mode, d_in, d_half);
        let g = g_outer * g_inner;
        if g > 1 {
            let w0 = w.clone().slice([0..d_in, 0..d_half]);
            let w1 = w.slice([0..d_in, d_half..d_tot]);
            return (
                split_k_matmul(x2.clone(), w0, g_outer, g_inner, d_in, d_half)
                    .reshape([b, s, d_half]),
                split_k_matmul(x2, w1, g_outer, g_inner, d_in, d_half).reshape([b, s, d_half]),
            );
        }
    }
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
    let x2 = x.reshape([n, d_in]);
    if mode != SplitKMode::Off {
        let (g_outer, g_inner) = pick_split_k_2stage(n, mode, d_in, d_third);
        let g = g_outer * g_inner;
        if g > 1 {
            let w0 = w.clone().slice([0..d_in, 0..d_third]);
            let w1 = w.clone().slice([0..d_in, d_third..(d_third * 2)]);
            let w2 = w.slice([0..d_in, (d_third * 2)..d_tot]);
            return (
                split_k_matmul(x2.clone(), w0, g_outer, g_inner, d_in, d_third)
                    .reshape([b, s, d_third]),
                split_k_matmul(x2.clone(), w1, g_outer, g_inner, d_in, d_third)
                    .reshape([b, s, d_third]),
                split_k_matmul(x2, w2, g_outer, g_inner, d_in, d_third).reshape([b, s, d_third]),
            );
        }
    }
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
fn fast_rms_inv<const D: usize>(x: &Tensor<D>, pure_f16_infer: bool) -> Tensor<D> {
    if x.dtype() == DType::F16 {
        if pure_f16_infer {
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
        }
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

/// Compute RMS inv-scale on contiguous `[B, S, H, Dh]` (keeps `line_size=8` `mean_dim(3)`),
/// then apply the multiply after `.swap_dims(1, 2)` so CubeCL fusion emits a contiguous
/// `[B, H, S, Dh]` tensor directly with zero extra copy kernel.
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

/// Fused 5-bank card-to-target pointer scoring:
/// concatenates `[my_char(3), 0(1), opp_char(3), 0(1), my_supp(4), my_summ(4), opp_summ(4)]`
/// directly into `[B, 20, PTR_DIM]`, executes a single BMM `[B, 10, 32] @ [B, 32, 20]`,
/// then selects each card's active bank via `hand_bank_oh [B, 10, 5]`.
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
    debug_assert_eq!(k_my_char.dims(), [bsz, MY_CHARS_LEN, PTR_DIM]);
    debug_assert_eq!(k_opp_char.dims(), [bsz, OPP_CHARS_LEN, PTR_DIM]);
    debug_assert_eq!(k_my_supp.dims(), [bsz, MY_SUPPORTS_LEN, PTR_DIM]);
    debug_assert_eq!(k_my_summ.dims(), [bsz, MY_SUMMONS_LEN, PTR_DIM]);
    debug_assert_eq!(k_opp_summ.dims(), [bsz, OPP_SUMMONS_LEN, PTR_DIM]);
    debug_assert_eq!(hand_bank_oh.dims(), [bsz, n_cards, PTR_BANKS]);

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

#[derive(Config, Debug)]
pub struct RetaimNetConfig {
    #[config(default = 8192)]
    pub vocab_size: usize,
    #[config(default = 128)]
    pub d_model: usize,
    #[config(default = 4)]
    pub n_heads: usize,
    #[config(default = 4)]
    pub n_layers: usize,
    #[config(default = false)]
    pub use_relu_sq: bool,
    #[config(default = 2)]
    pub ffn_mult: usize,
    #[config(default = 0)]
    pub actor_h3_blocks: usize,
    #[config(default = 1)]
    pub critic_h3_blocks: usize,
}

pub struct ForwardAllOut {
    pub log_probs: Tensor<2>,        // [B, 122] FP32
    pub v_oracle_logits: Tensor<2>,  // [B, 31]  FP32 HL-Gauss logits
    pub oracle_win_logit: Tensor<1>, // [B]      FP32 oracle win logit off critic_fc1
    pub p_win_logit: Tensor<1>,      // [B]      FP32 public win logit off ctx_h3
    pub belief_pred: Tensor<2>,      // [B, 64]  FP32
    pub aux_eor_hp: Tensor<1>,       // [B]      FP32 EOR HP delta prediction
    pub aux_eor_ko: Tensor<2>,       // [B, 2]   FP32 EOR KO logits [opp_ko_us, we_ko_opp]
    pub aux_char_surv: Tensor<2>, // [B, 6]   FP32 6-char EOR survival logits off core_out[:, 0..6, :]
}

/// Pre-RMSNorm residual `ReLU²` MLP block (`x + fc2(relu(fc1(rms_norm(x)))**2)`).
#[derive(Module, Debug)]
struct ResReLuSqBlock {
    fc1: Linear,
    fc2: Linear,
}

impl ResReLuSqBlock {
    fn new(dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(dim, hidden).with_bias(false).init(device),
            fc2: LinearConfig::new(hidden, dim).with_bias(false).init(device),
        }
    }

    #[inline]
    fn forward(&self, x: Tensor<2>, split_k: SplitKMode, pure_f16_infer: bool) -> Tensor<2> {
        let h = fast_rms_norm(x.clone(), pure_f16_infer);
        let r = relu(linear_2d(&self.fc1, h, split_k));
        x + linear_2d(&self.fc2, r.clone() * r, split_k)
    }
}

#[derive(Module, Debug)]
struct HybridBlock {
    // Alt-A1-Fixed cross-attention + Qwen per-head gate
    cross_q: Option<Linear>,
    cross_gate: Option<Linear>,
    cross_o: Option<Linear>,
    // Alt-A1-Fixed self-attention + Qwen per-head gate
    qkv: Option<Linear>,
    self_gate: Option<Linear>,
    o_proj: Option<Linear>,
    // SwiGLU (`!use_relu_sq`, `d_ff = 2d`)
    gate_up: Option<Linear>,
    down: Option<Linear>,
    // Ungated ReLU² (`use_relu_sq`, `d_ff = d * ffn_mult`)
    relu_fc1: Option<Linear>,
    relu_fc2: Option<Linear>,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl HybridBlock {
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
        // Ungated ReLU² uses `d * ffn_mult` (default 2d, optional 3d iso-param with SwiGLU 2d).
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
            scale: (head_dim as f32).sqrt().recip(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward(
        &self,
        mut x: Tensor<3>,
        k_ctx_t: &Tensor<4>,
        v_ctx: &Tensor<4>,
        ctx_bias: &Tensor<4>,
        w_dtype: FloatDType,
        is_infer: bool,
        pure_f16_infer: bool,
        pure_lowp_infer: bool,
        return_kv: bool,
    ) -> (Tensor<3>, Option<(Tensor<4>, Tensor<4>)>) {
        let [bsz, seq, d] = x.dims();
        let use_fused_infer = is_infer || pure_f16_infer || (pure_lowp_infer && cuda_fused_infer());
        let split_k = if is_infer && !pure_lowp_infer {
            SplitKMode::Off
        } else {
            split_k_mode(pure_lowp_infer)
        };

        // 1. Core -> Context Cross-Attention (32 x 64, shared projected K/V, additive bias, Qwen gate)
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
            let c_scores = q_c.matmul(k_ctx_t.clone()).mul_scalar(self.scale) + ctx_bias.clone();
            let c_attn = safe_attn_softmax(c_scores, w_dtype);
            let cross_out = c_attn.matmul(v_ctx.clone()).swap_dims(1, 2); // [B, S, H, Dh]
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
            let (q_raw, k_raw, v_raw) = if use_fused_infer {
                let mut parts = linear_3d(qkv, h_s.clone(), split_k).chunk(3, 2);
                let v = parts.pop().unwrap();
                let k = parts.pop().unwrap();
                let q = parts.pop().unwrap();
                (q, k, v)
            } else {
                linear_3d_split3(qkv, h_s.clone(), split_k)
            };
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
            let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(self.scale);
            let attn = safe_attn_softmax(scores, w_dtype);
            let self_out = attn.matmul(v).swap_dims(1, 2); // [B, S, H, Dh]
            let s_gate = sigmoid(linear_3d(self_gate, h_s, split_k)).unsqueeze_dim::<4>(3);
            x = x + linear_3d(o_proj, (self_out * s_gate).reshape([bsz, seq, d]), split_k);
            saved_kv
        } else {
            None
        };

        // 3. FFN (Core 32 tokens only)
        let h_f = fast_rms_norm(x.clone(), pure_f16_infer);
        let ff = match (&self.gate_up, &self.down, &self.relu_fc1, &self.relu_fc2) {
            (Some(gate_up), Some(down), _, _) => {
                let (gate, up) = if use_fused_infer {
                    let mut gu = linear_3d(gate_up, h_f, split_k).chunk(2, 2);
                    let up = gu.pop().unwrap();
                    let gate = gu.pop().unwrap();
                    (gate, up)
                } else {
                    linear_3d_split2(gate_up, h_f, split_k)
                };
                linear_3d(down, silu(gate) * up, split_k)
            }
            (_, _, Some(fc1), Some(fc2)) => {
                let r = relu(linear_3d(fc1, h_f, split_k));
                linear_3d(fc2, r.clone() * r, split_k)
            }
            _ => unreachable!("HybridBlock must configure either SwiGLU or ReLU² FFN"),
        };
        (x + ff, kv_out)
    }
}

impl RetaimNetConfig {
    pub fn init(&self, device: &Device) -> RetaimNet {
        assert!(
            self.n_layers >= 1,
            "RetaimNet requires n_layers >= 1, got {}",
            self.n_layers
        );
        assert!(
            self.ffn_mult >= 1,
            "RetaimNet requires ffn_mult >= 1, got {}",
            self.ffn_mult
        );
        let d = self.d_model;
        let n_heads = self.n_heads.max(1);
        let vocab_size = self.vocab_size.max(1);
        let d_pwin = (d / 2).max(1);

        // GPU-only non-Param constant buffers (migrated via Module impl, excluded from checkpoints)
        let dense_lut = build_dense_to_vocab_lut();
        debug_assert_eq!(dense_lut.len(), DENSE_VOCAB_SIZE);
        let dense_to_vocab = Tensor::<1, Int>::from_data(dense_lut.as_slice(), device);

        let sem_table = build_static_sem_table();
        debug_assert_eq!(sem_table.len(), VOCAB_SIZE * STATIC_SEM_DIM);
        let static_sem = Tensor::<1>::from_data(sem_table.as_slice(), device)
            .reshape([VOCAB_SIZE, STATIC_SEM_DIM]);

        let step = (HL_VMAX - HL_VMIN) / (HL_NUM_BINS - 1) as f32;
        let centers: Vec<f32> = (0..HL_NUM_BINS)
            .map(|k| HL_VMIN + k as f32 * step)
            .collect();
        let hl_bin_centers = Tensor::<1>::from_data(centers.as_slice(), device);

        let mut mull_bits = [0.0f32; MULLIGAN_HAND_LEN * MULLIGAN_MASKS_LEN];
        for i in 0..MULLIGAN_HAND_LEN {
            for m in 0..MULLIGAN_MASKS_LEN {
                mull_bits[i * MULLIGAN_MASKS_LEN + m] = if ((m >> i) & 1) != 0 { 1.0 } else { 0.0 };
            }
        }
        let mulligan_bits = Tensor::<1>::from_data(mull_bits.as_slice(), device)
            .reshape([MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN]);

        let id_emb = EmbeddingConfig::new(vocab_size, EMB_DIM).init(device);
        let equip_slot_emb = EmbeddingConfig::new(4, EMB_DIM).init(device);
        let char_equip_fc = LinearConfig::new(CHAR_EQUIP_IN_DIM, d)
            .with_bias(false)
            .init(device);

        let global_fc = LinearConfig::new(GLOBAL_FEAT_DIM, d).init(device);
        let token_fc = LinearConfig::new(TOKEN_IN_DIM, d)
            .with_bias(false)
            .init(device);

        let core_pos_emb = EmbeddingConfig::new(CORE_TOKENS, d).init(device);
        let ctx_pos_emb = EmbeddingConfig::new(CONTEXT_TOKENS, d).init(device);

        let head_dim = (d / n_heads).max(1);
        let cross_kv = LinearConfig::new(d, d * 2).with_bias(false).init(device);
        let blocks = (0..self.n_layers)
            .map(|i| {
                let (has_cross, has_self) = layer_schedule(i, self.n_layers);
                HybridBlock::new(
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

        // Reused-KV [9]x32 pointer cross-attention updating select_cands[0..5] & my_summons[5..9]
        let ptr_ctx_q = LinearConfig::new(d, d).with_bias(false).init(device);
        let ptr_ctx_gate = LinearConfig::new(d, n_heads).with_bias(false).init(device);
        let ptr_ctx_o = LinearConfig::new(d, d).with_bias(false).init(device);

        // Pooled context `[core_out[:, 29, :], masked_live_core_mean, g_proj] -> d`
        let ctx_fc = LinearConfig::new(d * 3, d).init(device);

        // Configurable H3 post-pooling residual trunks
        let actor_h3 = (0..self.actor_h3_blocks)
            .map(|_| ResReLuSqBlock::new(d, d * 2, device))
            .collect();
        let critic_h3 = (0..self.critic_h3_blocks)
            .map(|_| ResReLuSqBlock::new(d, d * 2, device))
            .collect();

        // Exact 122-action policy heads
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

        // HL-Gauss Asymmetric Oracle Critic + oracle win logit
        let critic_fc1 = LinearConfig::new(d + PRIVILEGED_DIM, d).init(device);
        let critic_hl = LinearConfig::new(d, HL_NUM_BINS).init(device);
        let critic_win = LinearConfig::new(d, 1).init(device);

        // Decoupled public win logit head
        let pwin_fc1 = LinearConfig::new(d, d_pwin).init(device);
        let pwin_fc2 = LinearConfig::new(d_pwin, 1).init(device);

        // 64-dim Belief Head
        let belief_fc1 = LinearConfig::new(d, d).init(device);
        let belief_fc2 = LinearConfig::new(d, PRIVILEGED_DIM).init(device);

        // EOR Auxiliary Heads (evaluated only in `forward_all`)
        let aux_eor_hp = LinearConfig::new(d, 1).init(device);
        let aux_eor_ko = LinearConfig::new(d, 2).init(device);
        let aux_char_surv = LinearConfig::new(d, 1).init(device);

        RetaimNet {
            dense_to_vocab,
            static_sem,
            hl_bin_centers,
            mulligan_bits,
            id_emb,
            equip_slot_emb,
            char_equip_fc,
            global_fc,
            token_fc,
            core_pos_emb,
            ctx_pos_emb,
            cross_kv,
            blocks,
            n_heads,
            head_dim,
            ffn_mult: self.ffn_mult,
            actor_h3_blocks: self.actor_h3_blocks,
            critic_h3_blocks: self.critic_h3_blocks,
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

#[derive(Module, Debug)]
pub struct RetaimNet {
    // GPU-only non-Param constant buffers (excluded from visit/map and checkpoints)
    dense_to_vocab: Tensor<1, Int>,
    static_sem: Tensor<2>,
    hl_bin_centers: Tensor<1>,
    mulligan_bits: Tensor<2>,
    // Trainable parameters
    id_emb: Embedding,
    equip_slot_emb: Embedding,
    char_equip_fc: Linear,
    global_fc: Linear,
    token_fc: Linear,
    core_pos_emb: Embedding,
    ctx_pos_emb: Embedding,
    cross_kv: Linear,
    blocks: Vec<HybridBlock>,
    n_heads: usize,
    head_dim: usize,
    ffn_mult: usize,
    actor_h3_blocks: usize,
    critic_h3_blocks: usize,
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

impl RetaimNet {
    /// Load PyTorch-exported `.safetensors` weights into this `RetaimNet` with fail-closed
    /// `__metadata__` validation (`arch`, `vocab_hash`, `dims`, `ffn_mult`, `actor_h3_blocks`,
    /// `critic_h3_blocks`) and automatic `Linear` weight transposition (`[out, in]` -> `[in, out]`)
    /// via `burn::store::PyTorchToBurnAdapter`.
    pub fn load_safetensors(
        mut self,
        path: &str,
        target_dtype: FloatDType,
    ) -> Result<Self, String> {
        let p = std::path::Path::new(path);
        let hdr = read_safetensors_header(p)?;
        let meta = safetensors_metadata(&hdr);
        let expected_hash = format!("{VOCAB_HASH:#018x}");
        let arch = meta
            .get("arch")
            .ok_or_else(|| format!("safetensors missing required `arch` metadata in {path}"))?;
        if arch != ARCH_NAME {
            return Err(format!(
                "safetensors arch mismatch in {path}: saved=`{arch}` expected=`{ARCH_NAME}`"
            ));
        }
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
        for (key, expected) in [
            ("ffn_mult", self.ffn_mult),
            ("actor_h3_blocks", self.actor_h3_blocks),
            ("critic_h3_blocks", self.critic_h3_blocks),
        ] {
            let raw = meta.get(key).ok_or_else(|| {
                format!("safetensors missing required `{key}` metadata in {path}")
            })?;
            let saved: usize = raw
                .parse()
                .map_err(|_| format!("safetensors invalid `{key}` metadata `{raw}` in {path}"))?;
            if saved != expected {
                return Err(format!(
                    "safetensors `{key}` mismatch in {path}: saved={saved} expected={expected}"
                ));
            }
        }

        let adapter = PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::from(target_dtype)));
        let mut store = SafetensorsStore::from_file(p).with_from_adapter(adapter);
        let res = self.load_from(&mut store).map_err(|e| format!("{e}"))?;
        if !res.missing.is_empty() {
            return Err(format!(
                "safetensors missing required tensors in {path}: {:?}",
                res.missing
            ));
        }
        if !res.errors.is_empty() {
            return Err(format!(
                "safetensors load errors in {path}: {:?}",
                res.errors
            ));
        }
        for key in &res.unused {
            if !key.starts_with("critic_") && !key.starts_with("aux_") {
                return Err(format!(
                    "safetensors unexpected unused tensor `{key}` in {path}"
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
        // Keep `hl_bin_centers` in FP32 for accurate HL-Gauss expected-value reduction.
    }

    /// Cast all floating-point parameters (and non-Param inference buffers `static_sem` /
    /// `mulligan_bits`, keeping `hl_bin_centers` FP32) of this module to `dtype`.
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

    /// FP32 exponential moving average update: `self = decay * self + (1 - decay) * src`.
    /// Walks `src` and `self` in deterministic visit order (never matches cross-instance `ParamId`).
    pub fn update_ema_from(&mut self, src: &Self, decay: f32) {
        struct CollectParams {
            params: Vec<Box<dyn Any>>,
        }
        impl ModuleVisitor for CollectParams {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.params.push(Box::new(param.val().detach()));
            }
        }
        let mut collector = CollectParams { params: Vec::new() };
        src.visit(&mut collector);

        struct EmaMapper {
            src_params: std::vec::IntoIter<Box<dyn Any>>,
            decay: f32,
        }
        impl ModuleMapper for EmaMapper {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                let src_box = self
                    .src_params
                    .next()
                    .expect("EMA src/dst parameter count mismatch");
                let src_t = *src_box
                    .downcast::<Tensor<D>>()
                    .expect("EMA src/dst parameter rank mismatch");
                let decay = self.decay;
                let one_minus = 1.0f32 - decay;
                param.map(|p| {
                    let p_dtype = p.dtype();
                    let updated = cast_f32(p.detach()).mul_scalar(decay)
                        + cast_f32(src_t).mul_scalar(one_minus);
                    match p_dtype {
                        DType::F16 => updated.cast(FloatDType::F16),
                        DType::BF16 => updated.cast(FloatDType::BF16),
                        _ => updated,
                    }
                })
            }
        }
        let mut mapper = EmaMapper {
            src_params: collector.params.into_iter(),
            decay,
        };
        *self = self.clone().map(&mut mapper);
        debug_assert!(
            mapper.src_params.next().is_none(),
            "EMA src had extra parameters"
        );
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
    fn embed_ids(
        &self,
        ids: Tensor<2, Int>,
        out_dtype: FloatDType,
        is_infer: bool,
        pure_lowp_infer: bool,
    ) -> Tensor<3> {
        let max_id_emb = (self.id_emb.weight.dims()[0].saturating_sub(1)) as i64;
        let ids = if max_id_emb < (VOCAB_SIZE - 1) as i64 {
            ids.clamp(0, max_id_emb)
        } else {
            ids
        };
        let emb = {
            #[cfg(any(feature = "metal", feature = "cuda", feature = "wgpu"))]
            {
                if is_infer || pure_lowp_infer {
                    // Pure inference (no backward): fast vectorized `float_select` without
                    // expanding a 32x index buffer for `gather`.
                    self.id_emb.forward(ids)
                } else {
                    // Training backward: `gather` triggers parallel atomic `scatter_add`
                    // instead of Burn's 32-thread serial `select_assign` embedding backward kernel.
                    let [bsz, seq] = ids.dims();
                    let w = self.id_emb.weight.val();
                    let d_emb = w.dims()[1];
                    let idx_2d = ids.reshape([bsz * seq, 1]).repeat_dim(1, d_emb);
                    w.gather(0, idx_2d).reshape([bsz, seq, d_emb])
                }
            }
            #[cfg(not(any(feature = "metal", feature = "cuda", feature = "wgpu")))]
            {
                let _ = (is_infer, pure_lowp_infer);
                self.id_emb.forward(ids)
            }
        };
        if emb.dtype() != DType::from(out_dtype) {
            emb.cast(out_dtype)
        } else {
            emb
        }
    }

    /// Encode `[B, 2436]` + `[B, 96]` dense token IDs + `[B, 24]` dense char equip IDs into
    /// `(ctx [B, D], core_out [B, 32, D], ptr_ctx [B, 9, D], hand_bank_oh [B, 10, 5])`.
    fn encode_backbone(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        need_policy_tensors: bool,
        is_infer: bool,
    ) -> (
        Tensor<2>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
    ) {
        let w_dtype = self.weight_float_dtype();
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_f16_infer = id_dtype == DType::F16;
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let use_fused_infer = is_infer || pure_f16_infer || (pure_lowp_infer && cuda_fused_infer());
        let split_k = if is_infer && !pure_lowp_infer {
            SplitKMode::Off
        } else {
            split_k_mode(pure_lowp_infer)
        };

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

        // Context 64 additive padding bias (`OPP_DECK_TOK_IDX = 95` is always present)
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

        // Extract 5-bank target routing one-hot (`t_feat[:, 6..16, 14..19]`)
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

        let eq_present_3d = char_equip_ids
            .clone()
            .greater_elem(0)
            .float()
            .cast(w_dtype)
            .reshape([bsz, TOTAL_CHARS_LEN, 4]);
        let eq_present_4d = eq_present_3d.clone().unsqueeze_dim::<4>(3); // [B, 6, 4, 1]

        let (core_raw, ctx_tok_raw) = if !use_fused_infer {
            // Training path: slice untracked inputs before embedding/projection and `cat` bottom-up
            // so `burn-autodiff` never allocates full-size zero buffers for sliced activations.
            let tok_mapped = self.remap_dense_ids(token_ids);
            let eq_mapped = self.remap_dense_ids(char_equip_ids);

            let tok_0_6 = tok_mapped.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN]);
            let tok_6_32 = tok_mapped
                .clone()
                .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS]);
            let tok_32_96 = tok_mapped
                .clone()
                .slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS]);

            let emb_0_6 = self.embed_ids(tok_0_6, w_dtype, is_infer, pure_lowp_infer);
            let emb_6_32 = self.embed_ids(tok_6_32, w_dtype, is_infer, pure_lowp_infer);
            let emb_32_96 = self.embed_ids(tok_32_96, w_dtype, is_infer, pure_lowp_infer);

            let sem_all = self.lookup_static_sem(tok_mapped, w_dtype);
            let sem_0_6 = sem_all
                .clone()
                .slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..STATIC_SEM_DIM]);
            let sem_6_32 =
                sem_all
                    .clone()
                    .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS, 0..STATIC_SEM_DIM]);
            let sem_32_96 =
                sem_all.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..STATIC_SEM_DIM]);

            let eq_vec = self
                .embed_ids(eq_mapped.clone(), w_dtype, is_infer, pure_lowp_infer)
                .reshape([bsz, TOTAL_CHARS_LEN, 4, EMB_DIM]);
            let eq_sem = self.lookup_static_sem(eq_mapped, w_dtype).reshape([
                bsz,
                TOTAL_CHARS_LEN,
                4,
                STATIC_SEM_DIM,
            ]);

            let t_0_6 = t_feat
                .clone()
                .slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..TOKEN_FEAT_DIM]);
            let t_6_32 =
                t_feat
                    .clone()
                    .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS, 0..TOKEN_FEAT_DIM]);
            let t_32_96 = t_feat.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..TOKEN_FEAT_DIM]);

            let raw_0_6 = silu(fast_rms_norm(
                linear_3d(
                    &self.token_fc,
                    Tensor::cat(vec![t_0_6, emb_0_6, sem_0_6], 2),
                    split_k,
                ),
                false,
            ));
            let eq_sum = (eq_vec * eq_present_4d.clone()).sum_dim(2).reshape([
                bsz,
                TOTAL_CHARS_LEN,
                EMB_DIM,
            ]);
            let slot_sum = eq_present_3d
                .reshape([bsz * TOTAL_CHARS_LEN, 4])
                .matmul(self.equip_slot_emb.weight.val())
                .reshape([bsz, TOTAL_CHARS_LEN, EMB_DIM]);
            let eq_sem_sum =
                (eq_sem * eq_present_4d)
                    .sum_dim(2)
                    .reshape([bsz, TOTAL_CHARS_LEN, STATIC_SEM_DIM]);
            let char_eq_in = Tensor::cat(vec![eq_sum + slot_sum, eq_sem_sum], 2);
            let char_eq_proj = linear_3d(&self.char_equip_fc, char_eq_in, split_k);
            let chars_fused = raw_0_6 + char_eq_proj;
            let core_rest = silu(fast_rms_norm(
                linear_3d(
                    &self.token_fc,
                    Tensor::cat(vec![t_6_32, emb_6_32, sem_6_32], 2),
                    split_k,
                ),
                false,
            ));
            let core_raw = Tensor::cat(vec![chars_fused, core_rest], 1); // [B, 32, D]
            let ctx_tok_raw = silu(fast_rms_norm(
                linear_3d(
                    &self.token_fc,
                    Tensor::cat(vec![t_32_96, emb_32_96, sem_32_96], 2),
                    split_k,
                ),
                false,
            )); // [B, 64, D]
            (core_raw, ctx_tok_raw)
        } else {
            let ids_all = Tensor::cat(vec![token_ids, char_equip_ids], 1);
            let mapped_all = self.remap_dense_ids(ids_all);
            let emb_all = self.embed_ids(mapped_all.clone(), w_dtype, is_infer, pure_lowp_infer); // [B, 120, 32]
            let sem_all = self.lookup_static_sem(mapped_all, w_dtype); // [B, 120, 64]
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
                .slice([
                    0..bsz,
                    NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                    0..EMB_DIM,
                ])
                .reshape([bsz, TOTAL_CHARS_LEN, 4, EMB_DIM]);
            let eq_sem = sem_all
                .slice([
                    0..bsz,
                    NUM_ENTITY_TOKENS..(NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS),
                    0..STATIC_SEM_DIM,
                ])
                .reshape([bsz, TOTAL_CHARS_LEN, 4, STATIC_SEM_DIM]);
            let slot_vec = self.equip_slot_emb.weight.val().reshape([1, 1, 4, EMB_DIM]);
            let char_eq_sum = ((eq_vec + slot_vec) * eq_present_4d.clone())
                .sum_dim(2)
                .reshape([bsz, TOTAL_CHARS_LEN, EMB_DIM]);
            let char_eq_sem_sum =
                (eq_sem * eq_present_4d)
                    .sum_dim(2)
                    .reshape([bsz, TOTAL_CHARS_LEN, STATIC_SEM_DIM]);
            let char_eq_in = Tensor::cat(vec![char_eq_sum, char_eq_sem_sum], 2);
            let char_eq_proj = linear_3d(&self.char_equip_fc, char_eq_in, split_k);
            let chars_fused =
                e_tok_raw.clone().slice([0..bsz, 0..TOTAL_CHARS_LEN, 0..d]) + char_eq_proj;
            let core_rest = e_tok_raw
                .clone()
                .slice([0..bsz, TOTAL_CHARS_LEN..CORE_TOKENS, 0..d]);
            let core_raw = Tensor::cat(vec![chars_fused, core_rest], 1); // [B, 32, D]
            let ctx_tok_raw = e_tok_raw.slice([0..bsz, CORE_TOKENS..NUM_ENTITY_TOKENS, 0..d]); // [B, 64, D]
            (core_raw, ctx_tok_raw)
        };

        // Add learned positional embeddings (+ broadcast `g_proj` onto Core 32)
        let core_pos = if split_k == SplitKMode::Train {
            let g = pick_split_k(bsz, split_k, 1, CORE_TOKENS * d);
            if g > 1 {
                let ones = Tensor::<2>::ones([g, 1], &g_proj.device()).cast(w_dtype);
                let pos_g = ones
                    .matmul(self.core_pos_emb.weight.val().reshape([1, CORE_TOKENS * d]))
                    .reshape([g, 1, CORE_TOKENS, d]);
                let g_4 = g_proj.clone().reshape([g, bsz / g, 1, d]);
                (pos_g + g_4).reshape([bsz, CORE_TOKENS, d])
            } else {
                self.core_pos_emb.weight.val().unsqueeze_dim::<3>(0)
                    + g_proj.clone().unsqueeze_dim::<3>(1)
            }
        } else {
            self.core_pos_emb.weight.val().unsqueeze_dim::<3>(0)
                + g_proj.clone().unsqueeze_dim::<3>(1)
        };
        let mut core = core_raw + core_pos;

        let ctx_tok = if split_k == SplitKMode::Train {
            let g = pick_split_k(bsz, split_k, 1, CONTEXT_TOKENS * d);
            if g > 1 {
                let ones = Tensor::<2>::ones([g, 1], &ctx_tok_raw.device()).cast(w_dtype);
                let pos_g = ones
                    .matmul(
                        self.ctx_pos_emb
                            .weight
                            .val()
                            .reshape([1, CONTEXT_TOKENS * d]),
                    )
                    .reshape([g, 1, CONTEXT_TOKENS, d]);
                (ctx_tok_raw.reshape([g, bsz / g, CONTEXT_TOKENS, d]) + pos_g).reshape([
                    bsz,
                    CONTEXT_TOKENS,
                    d,
                ])
            } else {
                ctx_tok_raw + self.ctx_pos_emb.weight.val().unsqueeze_dim::<3>(0)
            }
        } else {
            ctx_tok_raw + self.ctx_pos_emb.weight.val().unsqueeze_dim::<3>(0)
        };

        // Pre-normalize Context 64 and project shared K/V ONCE before the L HybridBlocks
        let ctx_tok_norm = fast_rms_norm(ctx_tok.clone(), pure_f16_infer);
        let (kc_raw, vc_raw) = if use_fused_infer {
            let mut parts = linear_3d(&self.cross_kv, ctx_tok_norm, split_k).chunk(2, 2);
            let v = parts.pop().unwrap();
            let k = parts.pop().unwrap();
            (k, v)
        } else {
            linear_3d_split2(&self.cross_kv, ctx_tok_norm, split_k)
        };
        let v_ctx = vc_raw
            .reshape([bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k_ctx_t = fast_rms_norm_swap12(
            kc_raw.reshape([bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim]),
            pure_f16_infer,
        )
        .swap_dims(2, 3);
        let n_blocks = self.blocks.len();
        let mut last_self_kv: Option<(Tensor<4>, Tensor<4>)> = None;
        for (i, blk) in self.blocks.iter().enumerate() {
            let return_kv = need_policy_tensors && i + 1 == n_blocks;
            let (next_core, kv_opt) = blk.forward(
                core,
                &k_ctx_t,
                &v_ctx,
                &ctx_bias,
                w_dtype,
                is_infer,
                pure_f16_infer,
                pure_lowp_infer,
                return_kv,
            );
            core = next_core;
            if kv_opt.is_some() {
                last_self_kv = kv_opt;
            }
        }

        // Reused-KV [9]x32 pointer cross-attention updating select_cands[0..5] & my_summons[5..9]
        let ptr_ctx = if need_policy_tensors {
            let (k_last, v_last) = last_self_kv.expect(
                "v6.0-final RetaimNet requires n_layers >= 1 with self-attention on the last block",
            );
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
            let attn_scale = (self.head_dim as f32).sqrt().recip();
            let p_scores = q_p.matmul(k_last.swap_dims(2, 3)).mul_scalar(attn_scale);
            let p_attn = safe_attn_softmax(p_scores, w_dtype);
            let p_out = p_attn.matmul(v_last).swap_dims(1, 2); // [B, 9, H, Dh]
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
            (ctx, Some(core), ptr_ctx, hand_bank_oh)
        } else {
            (ctx, None, None, None)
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
        ]); // [B, 3, D]
        let opp_chars = core_out.clone().slice([
            0..bsz,
            OPP_CHARS_TOK_START..(OPP_CHARS_TOK_START + OPP_CHARS_LEN),
            0..d,
        ]); // [B, 3, D]
        let my_hands = core_out.clone().slice([
            0..bsz,
            MY_HANDS_TOK_START..(MY_HANDS_TOK_START + MY_HANDS_LEN),
            0..d,
        ]); // [B, 10, D]
        let active_skills_all = core_out.clone().slice([
            0..bsz,
            ACTIVE_SKILLS_TOK_START..(ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN),
            0..d,
        ]); // [B, 5, D] (0..4 innate + 4 Technique)
        let my_supports = core_out.clone().slice([
            0..bsz,
            MY_SUPPORTS_TOK_START..(MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN),
            0..d,
        ]); // [B, 4, D]
        let opp_summons = core_out.clone().slice([
            0..bsz,
            OPP_SUMMONS_TOK_START..(OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN),
            0..d,
        ]); // [B, 4, D]
        let select_cands = ptr_ctx.clone().slice([
            0..bsz,
            SELECT_CANDS_CTX_START..(SELECT_CANDS_CTX_START + SELECT_CANDS_LEN),
            0..d,
        ]); // [B, 5, D]
        let my_summons = ptr_ctx.clone().slice([
            0..bsz,
            MY_SUMMONS_CTX_START..(MY_SUMMONS_CTX_START + MY_SUMMONS_LEN),
            0..d,
        ]); // [B, 4, D]

        // [0..3]: Switch(0..3)
        let sw_logits =
            linear_3d(&self.ptr_switch, my_chars.clone(), split_k).reshape([bsz, MY_CHARS_LEN]);

        // [3..7] + [121]: Innate skills (0..4) + dedicated Technique (4)
        let skill_all = linear_3d(&self.ptr_skill, active_skills_all, split_k)
            .reshape([bsz, ACTIVE_SKILLS_ALL_LEN]);
        let skill_logits = skill_all.clone().slice([0..bsz, 0..INNATE_SKILLS_LEN]);
        let tech_logit = skill_all.slice([0..bsz, INNATE_SKILLS_LEN..ACTIVE_SKILLS_ALL_LEN]);

        // [7..57] + [57..67]: 5-bank Card x Target Pointer (`10 x 5 = 50`) + Tuning (`10`)
        let hand_scalars = linear_3d(&self.ptr_hand_scalars, my_hands.clone(), split_k); // [B, 10, 2]
        let play_notarget = hand_scalars.clone().slice([0..bsz, 0..MY_HANDS_LEN, 0..1]); // [B, 10, 1]
        let tune_logits = hand_scalars
            .slice([0..bsz, 0..MY_HANDS_LEN, 1..2])
            .reshape([bsz, MY_HANDS_LEN]); // [B, 10]

        let q_card = linear_3d(&self.ptr_card_q, my_hands.clone(), split_k); // [B, 10, 32]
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
            .reshape([bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD]); // [B, 50]

        let head_meta = linear_2d(&self.head_meta, ctx_h3.clone(), split_k); // [B, 23]

        // [67]: DeclareEnd
        let declare_end_logit = head_meta.clone().slice([0..bsz, 0..1]);

        // [68..100]: Additive factorized Mulligan (`[B, 5] @ [5, 32] + head_meta[:, 1..2]`)
        let mull_hand = my_hands.slice([0..bsz, 0..MULLIGAN_HAND_LEN, 0..d]);
        let mull_w =
            linear_3d(&self.ptr_mulligan, mull_hand, split_k).reshape([bsz, MULLIGAN_HAND_LEN]);
        let mull_bits = if self.mulligan_bits.dtype() != DType::from(w_dtype) {
            self.mulligan_bits.clone().cast(w_dtype)
        } else {
            self.mulligan_bits.clone()
        };
        let mulligan_logits = mull_w.matmul(mull_bits) + head_meta.clone().slice([0..bsz, 1..2]);

        // [100..116]: RerollPreset (`16`)
        let reroll_logits = head_meta.clone().slice([0..bsz, 2..18]);

        // [116..121]: SelectCard Pointer (`5`) + `head_meta[:, 18..23]`
        let sel_q =
            linear_2d(&self.ptr_select_q, ctx_h3.clone(), split_k).reshape([bsz, 1, PTR_DIM]);
        let sel_k = linear_3d(&self.ptr_select_k, select_cands, split_k); // [B, 5, 32]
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
        // Always run masked log_softmax in FP32 so `-1e9` penalty never overflows FP16/BF16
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
    fn oracle_hl_logits_only(&self, ctx: Tensor<2>, priv_vec: Tensor<2>) -> Tensor<2> {
        let (v_h, split_k) = self.oracle_critic_hidden(ctx, priv_vec);
        cast_f32(linear_2d(&self.critic_hl, v_h, split_k))
    }

    #[inline]
    fn oracle_win_logit_only(&self, ctx: Tensor<2>, priv_vec: Tensor<2>) -> Tensor<1> {
        let (v_h, split_k) = self.oracle_critic_hidden(ctx, priv_vec);
        cast_f32(linear_2d(&self.critic_win, v_h, split_k).squeeze_dim::<1>(1))
    }

    #[inline]
    fn hl_expected_scalar(&self, v_oracle_logits_f32: Tensor<2>) -> Tensor<1> {
        let probs = softmax(v_oracle_logits_f32, 1);
        let centers = cast_f32(self.hl_bin_centers.clone()).unsqueeze_dim::<2>(0);
        (probs * centers).sum_dim(1).squeeze_dim::<1>(1)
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

    /// Masked policy log-probabilities `[B, 122]` and pooled context `[B, D]`.
    pub fn forward_policy(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true, true);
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

    /// Returns `(v_oracle_scalar [B], p_win_prob [B])` in FP32 (`p_win_prob = sigmoid(p_win_logit)`).
    pub fn forward_bootstrap(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
    ) -> (Tensor<1>, Tensor<1>) {
        let (ctx, _, _, _) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, false, true);
        let ctx_h3 = self.apply_actor_h3(ctx.clone());
        let v_logits = self.oracle_hl_logits_only(ctx, critic_priv);
        let v_oracle = self.hl_expected_scalar(v_logits);
        let p_win_prob = sigmoid(self.pwin_logit_from_ctx_h3(ctx_h3));
        (v_oracle, p_win_prob)
    }

    /// Returns `(log_probs [B, 122], v_oracle_scalar [B], p_win_prob [B])` in FP32.
    pub fn forward_rollout(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true, true);
        let ctx_h3 = self.apply_actor_h3(ctx.clone());
        let log_probs = self.policy_from_backbone(
            &ctx_h3,
            core_out.as_ref().unwrap(),
            ptr_ctx.as_ref().unwrap(),
            hand_bank_oh.unwrap(),
            action_mask,
        );
        let v_logits = self.oracle_hl_logits_only(ctx, critic_priv);
        let v_oracle = self.hl_expected_scalar(v_logits);
        let p_win_prob = sigmoid(self.pwin_logit_from_ctx_h3(ctx_h3));
        (log_probs, v_oracle, p_win_prob)
    }

    /// Returns `(log_probs [B, 122], value [B])` where `value = 2 * sigmoid(p_win_logit) - 1` in `[-1, 1]`.
    pub fn forward_search(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true, true);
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

    /// Returns `(log_probs [B, 122], value [B], belief [B, 64])` where `value = 2 * sigmoid(p_win_logit) - 1`.
    pub fn forward_search_with_belief(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true, true);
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

    /// Returns `(log_probs [B, 122], p_win_val [B], oracle_win_val [B])` in FP32, where each value
    /// is mapped via `2 * sigmoid(logit) - 1` into `[-1, 1]`.
    pub fn forward_search_with_oracle(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<1>) {
        let (ctx, core_out, ptr_ctx, hand_bank_oh) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true, true);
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

    /// Full training forward pass including HL-Gauss oracle critic, public win logit, belief head,
    /// and EOR auxiliary heads.
    pub fn forward_all(
        &self,
        actor_obs: Tensor<2>,
        token_ids: Tensor<2, Int>,
        char_equip_ids: Tensor<2, Int>,
        critic_priv: Tensor<2>,
        action_mask: Tensor<2>,
    ) -> ForwardAllOut {
        let id_dtype = self.id_emb.weight.val().dtype();
        let pure_lowp_infer = matches!(id_dtype, DType::F16 | DType::BF16);
        let split_k = split_k_mode(pure_lowp_infer);

        let (ctx, core_out, ptr_ctx, hand_bank_oh) =
            self.encode_backbone(actor_obs, token_ids, char_equip_ids, true, false);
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

        ForwardAllOut {
            log_probs,
            v_oracle_logits,
            oracle_win_logit,
            p_win_logit,
            belief_pred,
            aux_eor_hp,
            aux_eor_ko,
            aux_char_surv,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::encoder::{ACTOR_OBS_DIM, OPP_DECK_TOK_IDX};
    use retaim_env::rl_targets::hl_gauss_targets_f32;

    #[test]
    fn split_k_matmul_1stage_and_2stage_match_standard_fwd_and_bwd() {
        let infer_device = Device::default();
        let train_device = Device::autodiff(infer_device);
        let (rows, d_in, d_out) = (64usize, 16usize, 12usize);

        let x_data: Vec<f32> = (0..(rows * d_in))
            .map(|i| ((i as f32 * 0.173).sin()) * 0.5)
            .collect();
        let w_data: Vec<f32> = (0..(d_in * d_out))
            .map(|i| ((i as f32 * 0.291).cos()) * 0.4)
            .collect();
        let dy_data: Vec<f32> = (0..(rows * d_out))
            .map(|i| ((i as f32 * 0.117).sin()) * 0.3)
            .collect();

        let dy = Tensor::<1>::from_data(dy_data.as_slice(), &train_device).reshape([rows, d_out]);

        // Reference standard matmul
        let x_ref = Tensor::<1>::from_data(x_data.as_slice(), &train_device)
            .reshape([rows, d_in])
            .require_grad();
        let w_ref = Tensor::<1>::from_data(w_data.as_slice(), &train_device)
            .reshape([d_in, d_out])
            .require_grad();
        let y_ref = x_ref.clone().matmul(w_ref.clone());
        let y_ref_vec: Vec<f32> = y_ref.clone().into_data().try_to_vec().unwrap();
        let g_ref = (y_ref * dy.clone()).sum().backward();
        let dx_ref: Vec<f32> = x_ref
            .grad(&g_ref)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        let dw_ref: Vec<f32> = w_ref
            .grad(&g_ref)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();

        for (g_outer, g_inner, label) in [(1, 8, "1-stage"), (2, 4, "2-stage")] {
            let x = Tensor::<1>::from_data(x_data.as_slice(), &train_device)
                .reshape([rows, d_in])
                .require_grad();
            let w = Tensor::<1>::from_data(w_data.as_slice(), &train_device)
                .reshape([d_in, d_out])
                .require_grad();
            let y = split_k_matmul(x.clone(), w.clone(), g_outer, g_inner, d_in, d_out)
                .reshape([rows, d_out]);
            let y_vec: Vec<f32> = y.clone().into_data().try_to_vec().unwrap();
            let g = (y * dy.clone()).sum().backward();
            let dx: Vec<f32> = x.grad(&g).unwrap().into_data().try_to_vec().unwrap();
            let dw: Vec<f32> = w.grad(&g).unwrap().into_data().try_to_vec().unwrap();

            for (a, b) in y_vec.iter().zip(y_ref_vec.iter()) {
                assert!((a - b).abs() < 1e-4, "{label} fwd mismatch: {a} vs {b}");
            }
            for (a, b) in dx.iter().zip(dx_ref.iter()) {
                assert!((a - b).abs() < 1e-4, "{label} dX mismatch: {a} vs {b}");
            }
            for (a, b) in dw.iter().zip(dw_ref.iter()) {
                assert!((a - b).abs() < 1e-4, "{label} dW mismatch: {a} vs {b}");
            }
        }
    }

    #[test]
    fn fast_rms_norm_swap12_matches_rmsnorm_then_swap() {
        let device = Device::default();
        let data: Vec<f32> = (0..(2 * 4 * 3 * 8))
            .map(|i| ((i as f32 * 0.23).sin()) * 1.5)
            .collect();
        let x = Tensor::<1>::from_data(data.as_slice(), &device).reshape([2, 4, 3, 8]);
        let a: Vec<f32> = fast_rms_norm_swap12(x.clone(), false)
            .into_data()
            .try_to_vec()
            .unwrap();
        let b: Vec<f32> = fast_rms_norm(x, false)
            .swap_dims(1, 2)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(
                (x - y).abs() < 1e-5,
                "fast_rms_norm_swap12 mismatch: {x} vs {y}"
            );
        }
    }

    #[test]
    fn fused_5bank_pointer_scores_matches_explicit_reference() {
        let device = Device::default();
        let bsz = 3usize;
        let ptr_scale = (PTR_DIM as f32).sqrt().recip();

        let mk_vec = |len: usize, freq: f32, phase: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i as f32 * freq + phase).sin()) * 1.3 + 0.17)
                .collect()
        };
        let q_card = Tensor::<1>::from_data(
            mk_vec(bsz * MY_HANDS_LEN * PTR_DIM, 0.213, 0.3).as_slice(),
            &device,
        )
        .reshape([bsz, MY_HANDS_LEN, PTR_DIM]);
        let k_my_char = Tensor::<1>::from_data(
            mk_vec(bsz * MY_CHARS_LEN * PTR_DIM, 0.317, 1.1).as_slice(),
            &device,
        )
        .reshape([bsz, MY_CHARS_LEN, PTR_DIM]);
        let k_opp_char = Tensor::<1>::from_data(
            mk_vec(bsz * OPP_CHARS_LEN * PTR_DIM, 0.419, 2.3).as_slice(),
            &device,
        )
        .reshape([bsz, OPP_CHARS_LEN, PTR_DIM]);
        let k_my_supp = Tensor::<1>::from_data(
            mk_vec(bsz * MY_SUPPORTS_LEN * PTR_DIM, 0.523, 0.7).as_slice(),
            &device,
        )
        .reshape([bsz, MY_SUPPORTS_LEN, PTR_DIM]);
        let k_my_summ = Tensor::<1>::from_data(
            mk_vec(bsz * MY_SUMMONS_LEN * PTR_DIM, 0.631, 1.9).as_slice(),
            &device,
        )
        .reshape([bsz, MY_SUMMONS_LEN, PTR_DIM]);
        let k_opp_summ = Tensor::<1>::from_data(
            mk_vec(bsz * OPP_SUMMONS_LEN * PTR_DIM, 0.739, 2.9).as_slice(),
            &device,
        )
        .reshape([bsz, OPP_SUMMONS_LEN, PTR_DIM]);

        // Every batch exercises all 5 banks across the 10 hand slots (twice per bank).
        let mut bank_oh_data = vec![0.0f32; bsz * MY_HANDS_LEN * PTR_BANKS];
        for b in 0..bsz {
            for h in 0..MY_HANDS_LEN {
                let bank = (b * 2 + h) % PTR_BANKS;
                bank_oh_data[(b * MY_HANDS_LEN + h) * PTR_BANKS + bank] = 1.0;
            }
        }
        let hand_bank_oh = Tensor::<1>::from_data(bank_oh_data.as_slice(), &device).reshape([
            bsz,
            MY_HANDS_LEN,
            PTR_BANKS,
        ]);

        let fused = fused_5bank_pointer_scores(
            q_card.clone(),
            [
                k_my_char.clone(),
                k_opp_char.clone(),
                k_my_supp.clone(),
                k_my_summ.clone(),
                k_opp_summ.clone(),
            ],
            hand_bank_oh.clone(),
            ptr_scale,
            FloatDType::F32,
        );
        assert_eq!(fused.dims(), [bsz, MY_HANDS_LEN, PTR_TARGET_SLOTS]);

        // Explicit 5-bank reference formula
        let zeros_1 = Tensor::<3>::zeros([bsz, 1, PTR_DIM], &device);
        let k_my_char_pad = Tensor::cat(vec![k_my_char, zeros_1.clone()], 1);
        let k_opp_char_pad = Tensor::cat(vec![k_opp_char, zeros_1], 1);
        let s_my_char = q_card
            .clone()
            .matmul(k_my_char_pad.swap_dims(1, 2))
            .mul_scalar(ptr_scale);
        let s_opp_char = q_card
            .clone()
            .matmul(k_opp_char_pad.swap_dims(1, 2))
            .mul_scalar(ptr_scale);
        let s_my_supp = q_card
            .clone()
            .matmul(k_my_supp.swap_dims(1, 2))
            .mul_scalar(ptr_scale);
        let s_my_summ = q_card
            .clone()
            .matmul(k_my_summ.swap_dims(1, 2))
            .mul_scalar(ptr_scale);
        let s_opp_summ = q_card
            .matmul(k_opp_summ.swap_dims(1, 2))
            .mul_scalar(ptr_scale);

        let b0 = hand_bank_oh.clone().slice([0..bsz, 0..MY_HANDS_LEN, 0..1]);
        let b1 = hand_bank_oh.clone().slice([0..bsz, 0..MY_HANDS_LEN, 1..2]);
        let b2 = hand_bank_oh.clone().slice([0..bsz, 0..MY_HANDS_LEN, 2..3]);
        let b3 = hand_bank_oh.clone().slice([0..bsz, 0..MY_HANDS_LEN, 3..4]);
        let b4 = hand_bank_oh.slice([0..bsz, 0..MY_HANDS_LEN, 4..5]);
        let ref_out =
            s_my_char * b0 + s_opp_char * b1 + s_my_supp * b2 + s_my_summ * b3 + s_opp_summ * b4;

        let fused_vec: Vec<f32> = fused.into_data().try_to_vec().unwrap();
        let ref_vec: Vec<f32> = ref_out.into_data().try_to_vec().unwrap();
        assert_eq!(fused_vec.len(), ref_vec.len());

        let mut max_diff = 0.0f32;
        let mut nonchar_slot3_nonzero = 0usize;
        for b in 0..bsz {
            for h in 0..MY_HANDS_LEN {
                let bank = (b * 2 + h) % PTR_BANKS;
                for s in 0..PTR_TARGET_SLOTS {
                    let idx = (b * MY_HANDS_LEN + h) * PTR_TARGET_SLOTS + s;
                    let f = fused_vec[idx];
                    let r = ref_vec[idx];
                    let diff = (f - r).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    if s == 3 {
                        if bank < 2 {
                            assert_eq!(f, 0.0, "char bank {bank} slot 3 must be 0");
                        } else if f.abs() > 1e-4 {
                            nonchar_slot3_nonzero += 1;
                        }
                    }
                }
            }
        }
        assert!(
            nonchar_slot3_nonzero > 0,
            "expected non-zero slot-3 scores for non-char banks"
        );
        assert!(
            max_diff < 1e-5,
            "fused_5bank_pointer_scores max_diff={max_diff} >= 1e-5"
        );
    }

    #[test]
    fn hl_gauss_targets_sum_to_one_and_recover_mean() {
        assert!(hl_gauss_targets_f32(&[]).is_empty());

        let values = [
            -3.0f32,
            -1.5,
            -1.0,
            -0.37,
            0.0,
            0.1,
            0.73,
            1.0,
            1.5,
            3.0,
            f32::NAN,
        ];
        let targets = hl_gauss_targets_f32(&values);
        assert_eq!(targets.len(), values.len() * HL_NUM_BINS);

        let delta = (HL_VMAX - HL_VMIN) / (HL_NUM_BINS - 1) as f32;
        for (row_idx, &v) in values.iter().enumerate() {
            let row = &targets[row_idx * HL_NUM_BINS..(row_idx + 1) * HL_NUM_BINS];
            let mut sum = 0.0f32;
            let mut mean = 0.0f32;
            for (k, &p) in row.iter().enumerate() {
                assert!(p.is_finite() && p >= 0.0, "invalid prob {p} for v={v}");
                sum += p;
                mean += p * (HL_VMIN + k as f32 * delta);
            }
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "HL-Gauss row sum mismatch for v={v}: {sum}"
            );
            if v.is_finite() && v.abs() <= 1.0 {
                assert!(
                    (mean - v).abs() < 1e-3,
                    "HL-Gauss mean mismatch for v={v}: {mean}"
                );
            } else if v >= 1.5 {
                assert!(mean > 1.4, "HL-Gauss upper boundary mean too low: {mean}");
            } else if v <= -1.5 {
                assert!(mean < -1.4, "HL-Gauss lower boundary mean too high: {mean}");
            } else {
                assert!(mean.abs() < 1e-5, "HL-Gauss NaN mean should be 0: {mean}");
            }
        }

        // Exact symmetry around 0.0
        let zero_row = &targets[4 * HL_NUM_BINS..5 * HL_NUM_BINS];
        for k in 0..HL_NUM_BINS {
            assert!(
                (zero_row[k] - zero_row[HL_NUM_BINS - 1 - k]).abs() < 1e-6,
                "HL-Gauss asymmetry at bin {k}"
            );
        }
    }

    #[test]
    fn v5_compact_core32_ctx64_swiglu_and_relu_sq_fwd_bwd_and_ema() {
        let infer_device = Device::default();
        let train_device = Device::autodiff(infer_device.clone());
        let bsz = 2usize;
        let d = 32usize;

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
            // Route first 5 hand slots through each of the 5 target banks
            for bank in 0..5usize {
                let row_base =
                    g_base + GLOBAL_FEAT_DIM + (MY_HANDS_TOK_START + bank) * TOKEN_FEAT_DIM;
                obs_vec[row_base + HAND_BANK_FEAT_START + bank] = 1.0;
            }
            eq_vec[b * CHAR_EQUIP_SLOTS] = 205;
            eq_vec[b * CHAR_EQUIP_SLOTS + 3] = 212;
            for i in 0..PRIVILEGED_DIM {
                priv_vec[b * PRIVILEGED_DIM + i] = ((b * 11 + i) as f32 * 0.17).sin() * 0.25;
            }
            // Legal actions spanning switch, skill, play, tune, declare end, mulligan, reroll, select, technique
            let m_base = b * ACTION_SPACE_SIZE;
            for &idx in &[0, 3, 7, 8, 12, 18, 24, 30, 57, 67, 68, 75, 100, 116, 121] {
                mask_vec[m_base + idx] = 1.0;
            }
        }

        let obs_t =
            Tensor::<1>::from_data(obs_vec.as_slice(), &train_device).reshape([bsz, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(tok_vec.as_slice(), &train_device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let eq_t = Tensor::<1, Int>::from_data(eq_vec.as_slice(), &train_device)
            .reshape([bsz, CHAR_EQUIP_SLOTS]);
        let priv_t = Tensor::<1>::from_data(priv_vec.as_slice(), &train_device)
            .reshape([bsz, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(mask_vec.as_slice(), &train_device)
            .reshape([bsz, ACTION_SPACE_SIZE]);

        for use_relu_sq in [false, true] {
            let model = RetaimNetConfig::new()
                .with_d_model(d)
                .with_n_heads(4)
                .with_n_layers(2)
                .with_use_relu_sq(use_relu_sq)
                .init(&train_device);

            let out = model.forward_all(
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

            let lp_vec: Vec<f32> = out.log_probs.clone().into_data().try_to_vec().unwrap();
            for b in 0..bsz {
                let mut prob_sum = 0.0f32;
                for a in 0..ACTION_SPACE_SIZE {
                    let lp = lp_vec[b * ACTION_SPACE_SIZE + a];
                    assert!(lp.is_finite(), "non-finite log_prob at b={b}, a={a}");
                    if mask_vec[b * ACTION_SPACE_SIZE + a] > 0.5 {
                        prob_sum += lp.exp();
                    } else {
                        assert!(lp < -1e6, "illegal action not masked at a={a}: {lp}");
                    }
                }
                assert!(
                    (prob_sum - 1.0).abs() < 1e-4,
                    "prob sum mismatch (relu_sq={use_relu_sq}): {prob_sum}"
                );
            }

            // Cross-check forward_search, forward_search_with_belief, forward_rollout, forward_bootstrap, forward_policy
            let (s_lp, s_val) =
                model.forward_search(obs_t.clone(), tok_t.clone(), eq_t.clone(), msk_t.clone());
            let (sb_lp, sb_val, sb_bel) = model.forward_search_with_belief(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                msk_t.clone(),
            );
            let (r_lp, r_vo, r_pw) = model.forward_rollout(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone(),
                msk_t.clone(),
            );
            let (b_vo, b_pw) =
                model.forward_bootstrap(obs_t.clone(), tok_t.clone(), eq_t.clone(), priv_t.clone());
            let (p_lp, p_ctx) =
                model.forward_policy(obs_t.clone(), tok_t.clone(), eq_t.clone(), msk_t.clone());
            assert_eq!(p_ctx.dims(), [bsz, d]);

            let pwin_vec: Vec<f32> = out.p_win_logit.clone().into_data().try_to_vec().unwrap();
            let s_val_vec: Vec<f32> = s_val.into_data().try_to_vec().unwrap();
            let sb_val_vec: Vec<f32> = sb_val.into_data().try_to_vec().unwrap();
            let r_pw_vec: Vec<f32> = r_pw.into_data().try_to_vec().unwrap();
            let b_pw_vec: Vec<f32> = b_pw.into_data().try_to_vec().unwrap();
            let r_vo_vec: Vec<f32> = r_vo.into_data().try_to_vec().unwrap();
            let b_vo_vec: Vec<f32> = b_vo.into_data().try_to_vec().unwrap();

            for b in 0..bsz {
                let sig = 1.0 / (1.0 + (-pwin_vec[b]).exp());
                let expected_val = 2.0 * sig - 1.0;
                assert!((-1.0..=1.0).contains(&s_val_vec[b]));
                assert!((s_val_vec[b] - expected_val).abs() < 1e-5);
                assert!((sb_val_vec[b] - expected_val).abs() < 1e-5);
                assert!((r_pw_vec[b] - sig).abs() < 1e-5);
                assert!((b_pw_vec[b] - sig).abs() < 1e-5);
                assert!((r_vo_vec[b] - b_vo_vec[b]).abs() < 1e-5);
            }
            for lp_other in [s_lp, sb_lp, r_lp, p_lp] {
                let other_vec: Vec<f32> = lp_other.into_data().try_to_vec().unwrap();
                for (x, y) in lp_vec.iter().zip(other_vec.iter()) {
                    assert!((x - y).abs() < 1e-5, "log_prob parity mismatch: {x} vs {y}");
                }
            }
            assert_eq!(sb_bel.dims(), [bsz, PRIVILEGED_DIM]);

            // Backward pass across every head
            let loss = (out.log_probs * msk_t.clone()).mean()
                + out.v_oracle_logits.mean()
                + out.oracle_win_logit.mean()
                + out.p_win_logit.mean()
                + out.belief_pred.mean()
                + out.aux_eor_hp.mean()
                + out.aux_eor_ko.mean()
                + out.aux_char_surv.mean();
            let grads = loss.backward();
            let g_check = [
                ("id_emb", model.id_emb.weight.val().grad(&grads)),
                ("token_fc", model.token_fc.weight.val().grad(&grads)),
                (
                    "char_equip_fc",
                    model.char_equip_fc.weight.val().grad(&grads),
                ),
                ("core_pos_emb", model.core_pos_emb.weight.val().grad(&grads)),
                ("ctx_pos_emb", model.ctx_pos_emb.weight.val().grad(&grads)),
                ("cross_kv", model.cross_kv.weight.val().grad(&grads)),
                (
                    "ptr_my_summ_k",
                    model.ptr_my_summ_k.weight.val().grad(&grads),
                ),
                ("ptr_mulligan", model.ptr_mulligan.weight.val().grad(&grads)),
                ("ptr_select_k", model.ptr_select_k.weight.val().grad(&grads)),
                ("ptr_skill", model.ptr_skill.weight.val().grad(&grads)),
                ("critic_hl", model.critic_hl.weight.val().grad(&grads)),
                ("critic_win", model.critic_win.weight.val().grad(&grads)),
                ("pwin_fc2", model.pwin_fc2.weight.val().grad(&grads)),
                ("belief_fc2", model.belief_fc2.weight.val().grad(&grads)),
                ("aux_eor_hp", model.aux_eor_hp.weight.val().grad(&grads)),
                ("aux_eor_ko", model.aux_eor_ko.weight.val().grad(&grads)),
                (
                    "aux_char_surv",
                    model.aux_char_surv.weight.val().grad(&grads),
                ),
            ];
            for (name, grad_opt) in g_check {
                let g = grad_opt.unwrap_or_else(|| {
                    panic!("missing gradient for {name} (relu_sq={use_relu_sq})")
                });
                let vals: Vec<f32> = g.into_data().try_to_vec().unwrap();
                assert!(
                    vals.iter().all(|v| v.is_finite()),
                    "non-finite gradient for {name} (relu_sq={use_relu_sq})"
                );
            }
        }

        // Verify EMA update moves weights smoothly toward `src`
        let cfg = RetaimNetConfig::new()
            .with_d_model(d)
            .with_n_heads(4)
            .with_n_layers(1);
        let mut ema = cfg.init(&infer_device);
        let src = cfg.init(&infer_device);
        let old_w: Vec<f32> = ema.pwin_fc2.weight.val().into_data().try_to_vec().unwrap();
        let src_w: Vec<f32> = src.pwin_fc2.weight.val().into_data().try_to_vec().unwrap();
        let decay = 0.7f32;
        ema.update_ema_from(&src, decay);
        let new_w: Vec<f32> = ema.pwin_fc2.weight.val().into_data().try_to_vec().unwrap();
        for ((&o, &s), &n) in old_w.iter().zip(src_w.iter()).zip(new_w.iter()) {
            let expected = decay * o + (1.0 - decay) * s;
            assert!(
                (n - expected).abs() < 1e-5,
                "EMA mismatch: {n} vs {expected}"
            );
        }

        // Verify Alt-A1-Fixed layer schedule on n_layers = 4 and n_layers = 6
        let hop4_cfg = RetaimNetConfig::new()
            .with_d_model(d)
            .with_n_heads(4)
            .with_n_layers(4);
        let hop4_model = hop4_cfg.init(&infer_device);
        assert!(hop4_model.blocks[0].cross_q.is_some() && hop4_model.blocks[0].qkv.is_some());
        assert!(hop4_model.blocks[1].cross_q.is_none() && hop4_model.blocks[1].qkv.is_none());
        assert!(hop4_model.blocks[2].cross_q.is_some() && hop4_model.blocks[2].qkv.is_none());
        assert!(hop4_model.blocks[3].cross_q.is_none() && hop4_model.blocks[3].qkv.is_some());

        let hop6_model = RetaimNetConfig::new()
            .with_d_model(d)
            .with_n_heads(4)
            .with_n_layers(6)
            .with_ffn_mult(3)
            .with_actor_h3_blocks(1)
            .with_critic_h3_blocks(2)
            .init(&infer_device);
        let expected_l6 = [
            (true, true),
            (false, false),
            (false, true),
            (true, false),
            (false, false),
            (false, true),
        ];
        for (i, &(ec, es)) in expected_l6.iter().enumerate() {
            assert_eq!(
                hop6_model.blocks[i].cross_q.is_some(),
                ec,
                "L6 block {i} cross"
            );
            assert_eq!(hop6_model.blocks[i].qkv.is_some(), es, "L6 block {i} self");
        }
        assert_eq!(hop6_model.actor_h3.len(), 1);
        assert_eq!(hop6_model.critic_h3.len(), 2);

        // Verify masked live-Core mean excludes empty pad slots and REGISTER_TOK_IDX (31),
        // and guards an all-empty row via clamp_min(1.0).
        let mut core_data = vec![0.0f32; 2 * CORE_TOKENS * 2];
        let mut live_data = vec![0.0f32; 2 * REGISTER_TOK_IDX];
        // Row 0: two live slots (values [2, 4] and [6, 8]), padded slot with 999, register with 1000
        core_data[0] = 2.0;
        core_data[1] = 4.0;
        live_data[0] = 1.0;
        core_data[2] = 6.0;
        core_data[3] = 8.0;
        live_data[1] = 1.0;
        core_data[4] = 999.0;
        core_data[5] = -999.0;
        live_data[2] = 0.0;
        core_data[REGISTER_TOK_IDX * 2] = 1000.0;
        core_data[REGISTER_TOK_IDX * 2 + 1] = -1000.0;
        // Row 1: all padded (divisor guarded by clamp_min(1.0)) + huge register value
        core_data[CORE_TOKENS * 2 + REGISTER_TOK_IDX * 2] = 500.0;
        core_data[CORE_TOKENS * 2 + REGISTER_TOK_IDX * 2 + 1] = -500.0;
        let core_t = Tensor::<1>::from_data(core_data.as_slice(), &infer_device).reshape([
            2,
            CORE_TOKENS,
            2,
        ]);
        let live_t = Tensor::<1>::from_data(live_data.as_slice(), &infer_device).reshape([
            2,
            REGISTER_TOK_IDX,
            1,
        ]);
        let mean_v: Vec<f32> = masked_live_core_mean(core_t, live_t)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!((mean_v[0] - 4.0).abs() < 1e-6 && (mean_v[1] - 6.0).abs() < 1e-6);
        assert!(mean_v[2].abs() < 1e-6 && mean_v[3].abs() < 1e-6);

        // Verify custom vocab_size != 8192 remains safe for id_emb and static_sem lookups
        let custom_model = RetaimNetConfig::new()
            .with_vocab_size(5400)
            .with_d_model(d)
            .with_n_heads(4)
            .with_n_layers(1)
            .init(&infer_device);
        let obs_i =
            Tensor::<1>::from_data(obs_vec.as_slice(), &infer_device).reshape([bsz, ACTOR_OBS_DIM]);
        let tok_i = Tensor::<1, Int>::from_data(tok_vec.as_slice(), &infer_device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let eq_i = Tensor::<1, Int>::from_data(eq_vec.as_slice(), &infer_device)
            .reshape([bsz, CHAR_EQUIP_SLOTS]);
        let msk_i = Tensor::<1>::from_data(mask_vec.as_slice(), &infer_device)
            .reshape([bsz, ACTION_SPACE_SIZE]);
        let (c_lp, c_val) = custom_model.forward_search(obs_i, tok_i, eq_i, msk_i);
        assert_eq!(c_lp.dims(), [bsz, ACTION_SPACE_SIZE]);
        assert_eq!(c_val.dims(), [bsz]);
    }

    #[test]
    fn safetensors_pytorch_adapter_roundtrip_and_fail_closed_vocab_hash() {
        use burn::store::{BurnToPyTorchAdapter, ModuleSnapshot, SafetensorsStore};

        let device = Device::default();
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(4)
            .with_n_layers(2)
            .with_use_relu_sq(true)
            .with_ffn_mult(2)
            .with_actor_h3_blocks(0)
            .with_critic_h3_blocks(1);
        let src = cfg.init(&device);

        let expected_hash = format!("{VOCAB_HASH:#018x}");
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let ok_path = std::env::temp_dir().join(format!("retaim_st_ok_{ts}.safetensors"));
        let bad_path = std::env::temp_dir().join(format!("retaim_st_bad_{ts}.safetensors"));
        let bad_ffn_path = std::env::temp_dir().join(format!("retaim_st_bad_ffn_{ts}.safetensors"));

        let mut store_ok = SafetensorsStore::from_file(&ok_path)
            .overwrite(true)
            .with_to_adapter(BurnToPyTorchAdapter)
            .metadata("arch", ARCH_NAME)
            .metadata("vocab_hash", &expected_hash)
            .metadata("dims", SAFETENSORS_DIMS_STR)
            .metadata("ffn_mult", "2")
            .metadata("actor_h3_blocks", "0")
            .metadata("critic_h3_blocks", "1");
        src.save_into(&mut store_ok).expect("save ok safetensors");

        let dst = cfg
            .init(&device)
            .load_safetensors(ok_path.to_str().unwrap(), FloatDType::F32)
            .expect("load ok safetensors");

        let n = 2usize;
        let obs = Tensor::<2>::zeros([n, ACTOR_OBS_DIM], &device);
        let tok = Tensor::<2, Int>::zeros([n, NUM_ENTITY_TOKENS], &device);
        let eq = Tensor::<2, Int>::zeros([n, CHAR_EQUIP_SLOTS], &device);
        let msk = Tensor::<2>::ones([n, ACTION_SPACE_SIZE], &device);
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

        let mut store_bad = SafetensorsStore::from_file(&bad_path)
            .overwrite(true)
            .with_to_adapter(BurnToPyTorchAdapter)
            .metadata("arch", ARCH_NAME)
            .metadata("vocab_hash", "0x000000000000dead")
            .metadata("dims", SAFETENSORS_DIMS_STR)
            .metadata("ffn_mult", "2")
            .metadata("actor_h3_blocks", "0")
            .metadata("critic_h3_blocks", "1");
        src.save_into(&mut store_bad).expect("save bad safetensors");
        let err = cfg
            .init(&device)
            .load_safetensors(bad_path.to_str().unwrap(), FloatDType::F32)
            .unwrap_err();
        assert!(
            err.contains("vocab_hash mismatch"),
            "unexpected error: {err}"
        );

        let mut store_bad_ffn = SafetensorsStore::from_file(&bad_ffn_path)
            .overwrite(true)
            .with_to_adapter(BurnToPyTorchAdapter)
            .metadata("arch", ARCH_NAME)
            .metadata("vocab_hash", &expected_hash)
            .metadata("dims", SAFETENSORS_DIMS_STR)
            .metadata("ffn_mult", "3")
            .metadata("actor_h3_blocks", "0")
            .metadata("critic_h3_blocks", "1");
        src.save_into(&mut store_bad_ffn)
            .expect("save bad ffn safetensors");
        let err_ffn = cfg
            .init(&device)
            .load_safetensors(bad_ffn_path.to_str().unwrap(), FloatDType::F32)
            .unwrap_err();
        assert!(
            err_ffn.contains("ffn_mult") && err_ffn.contains("mismatch"),
            "unexpected error: {err_ffn}"
        );

        let _ = std::fs::remove_file(&ok_path);
        let _ = std::fs::remove_file(&bad_path);
        let _ = std::fs::remove_file(&bad_ffn_path);
    }

    #[test]
    fn forward_search_with_oracle_matches_forward_all() {
        let device = Device::default();
        let bsz = 3usize;
        let d = 32usize;

        let mut obs_vec = vec![0.0f32; bsz * ACTOR_OBS_DIM];
        let mut tok_vec = vec![0i32; bsz * NUM_ENTITY_TOKENS];
        let mut eq_vec = vec![0i32; bsz * CHAR_EQUIP_SLOTS];
        let mut priv_vec = vec![0.0f32; bsz * PRIVILEGED_DIM];
        let mut mask_vec = vec![0.0f32; bsz * ACTION_SPACE_SIZE];

        for b in 0..bsz {
            let g_base = b * ACTOR_OBS_DIM;
            for i in 0..GLOBAL_FEAT_DIM {
                obs_vec[g_base + i] = ((b * 13 + i) as f32 * 0.17).sin() * 0.45;
            }
            for t in 0..NUM_ENTITY_TOKENS {
                let row_base = g_base + GLOBAL_FEAT_DIM + t * TOKEN_FEAT_DIM;
                let present = t < 29 || t == OPP_DECK_TOK_IDX || t == SELECT_CANDS_TOK_START;
                obs_vec[row_base] = if present { 1.0 } else { 0.0 };
                if present {
                    obs_vec[row_base + 1] = ((t + b * 5) as f32 * 0.23).cos() * 0.35;
                }
                tok_vec[b * NUM_ENTITY_TOKENS + t] = match t {
                    0..=5 => 1 + ((t + b) % 10) as i32,
                    6..=15 => 200 + ((t + b * 3) % 50) as i32,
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
            for i in 0..PRIVILEGED_DIM {
                priv_vec[b * PRIVILEGED_DIM + i] = ((b * 19 + i) as f32 * 0.29).sin() * 0.4;
            }
            let m_base = b * ACTION_SPACE_SIZE;
            for &idx in &[0, 3, 7, 8, 57, 67, 100, 116, 121] {
                mask_vec[m_base + idx] = 1.0;
            }
        }

        let obs_t =
            Tensor::<1>::from_data(obs_vec.as_slice(), &device).reshape([bsz, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(tok_vec.as_slice(), &device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let eq_t = Tensor::<1, Int>::from_data(eq_vec.as_slice(), &device)
            .reshape([bsz, CHAR_EQUIP_SLOTS]);
        let priv_t =
            Tensor::<1>::from_data(priv_vec.as_slice(), &device).reshape([bsz, PRIVILEGED_DIM]);
        let msk_t =
            Tensor::<1>::from_data(mask_vec.as_slice(), &device).reshape([bsz, ACTION_SPACE_SIZE]);

        for use_relu_sq in [false, true] {
            let model = RetaimNetConfig::new()
                .with_d_model(d)
                .with_n_heads(4)
                .with_n_layers(2)
                .with_use_relu_sq(use_relu_sq)
                .init(&device);

            let full = model.forward_all(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone(),
                msk_t.clone(),
            );
            let (s_lp, s_pwin, s_owin) = model.forward_search_with_oracle(
                obs_t.clone(),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone(),
                msk_t.clone(),
            );

            assert_eq!(s_lp.dims(), [bsz, ACTION_SPACE_SIZE]);
            assert_eq!(s_pwin.dims(), [bsz]);
            assert_eq!(s_owin.dims(), [bsz]);

            let full_lp: Vec<f32> = full.log_probs.into_data().try_to_vec().unwrap();
            let s_lp_v: Vec<f32> = s_lp.into_data().try_to_vec().unwrap();
            let full_pw: Vec<f32> = full.p_win_logit.into_data().try_to_vec().unwrap();
            let full_ow: Vec<f32> = full.oracle_win_logit.into_data().try_to_vec().unwrap();
            let s_pw_v: Vec<f32> = s_pwin.into_data().try_to_vec().unwrap();
            let s_ow_v: Vec<f32> = s_owin.into_data().try_to_vec().unwrap();

            for (a, b) in full_lp.iter().zip(s_lp_v.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "log_probs mismatch (relu_sq={use_relu_sq}): {a} vs {b}"
                );
            }
            for b in 0..bsz {
                let exp_pw = 2.0 / (1.0 + (-full_pw[b]).exp()) - 1.0;
                let exp_ow = 2.0 / (1.0 + (-full_ow[b]).exp()) - 1.0;
                assert!(s_pw_v[b].is_finite() && (-1.0..=1.0).contains(&s_pw_v[b]));
                assert!(s_ow_v[b].is_finite() && (-1.0..=1.0).contains(&s_ow_v[b]));
                assert!(
                    (s_pw_v[b] - exp_pw).abs() < 1e-5,
                    "p_win_val mismatch (relu_sq={use_relu_sq}): {} vs {exp_pw}",
                    s_pw_v[b]
                );
                assert!(
                    (s_ow_v[b] - exp_ow).abs() < 1e-5,
                    "oracle_win_val mismatch (relu_sq={use_relu_sq}): {} vs {exp_ow}",
                    s_ow_v[b]
                );
            }
        }
    }
}
