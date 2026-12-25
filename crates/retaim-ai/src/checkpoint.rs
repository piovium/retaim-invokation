// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Inference checkpoint loading, fail-closed metadata validation, preset config defaults,
// and paired-seat evaluation helpers for Burn 0.22 `RetaimNet`.
// Training lives exclusively in `train/` (PyTorch CUDA trainer).

use std::path::Path;

use burn::prelude::*;
use burn::tensor::FloatDType;
use retaim_core::action::{ACTION_SPACE_SIZE, IDX_DECLARE_END};
use retaim_core::deck_pool::DeckPool;
use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, MY_DECK_SLOTS, NUM_ENTITY_TOKENS};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::generated::vocab::VOCAB_HASH;
use retaim_env::ARCH_NAME;
pub use retaim_env::decks::resolve_deck_pool;
use retaim_env::decks::{build_mutated_meta_pool, build_unseen_synergy_pool};
use retaim_env::vec_env::{RustBatchEnv, StepBatchOut};
use retaim_search::evaluator::{LEAVES_STRIDE, SearchEvaluator};

use crate::inference::DirectEvaluator;
use crate::model::{RetaimNet, RetaimNetConfig, read_safetensors_header, safetensors_metadata};
use crate::model_v7::{ARCH_V7_NAME, BurnSearchModel, LoadedModel, RetaimNetV7Config};
use crate::model_v9::{ARCH_V9_NAME, RetaimNetV9Config};

/// Architecture and default checkpoint stem presets shared across `eval`, `bot`, `arena`, and `koth`.
#[derive(Clone, Debug)]
pub struct PresetConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub use_relu_sq: bool,
    pub ffn_mult: usize,
    pub actor_h3_blocks: usize,
    pub critic_h3_blocks: usize,
    pub save_path: String,
}

impl Default for PresetConfig {
    fn default() -> Self {
        Self {
            d_model: 128,
            n_heads: 4,
            n_layers: 3,
            use_relu_sq: false,
            ffn_mult: 2,
            actor_h3_blocks: 0,
            critic_h3_blocks: 1,
            save_path: "checkpoints/burn_latest".to_string(),
        }
    }
}

impl PresetConfig {
    /// Apply preset architecture defaults (`m4`, `m4-pro`, `l4`, `cpu`).
    pub fn from_preset(preset: &str) -> Self {
        match preset {
            "m4" => Self {
                d_model: 128,
                n_heads: 4,
                n_layers: 3,
                save_path: "checkpoints/m4_sota_v35".to_string(),
                ..Self::default()
            },
            "m4-pro" => Self {
                d_model: 192,
                n_heads: 6,
                n_layers: 4,
                save_path: "checkpoints/m4_pro_sota_v35".to_string(),
                ..Self::default()
            },
            "l4" => Self {
                d_model: 256,
                n_heads: 8,
                n_layers: 4,
                save_path: "checkpoints/gcp_l4_sota_v50".to_string(),
                ..Self::default()
            },
            "cpu" => Self {
                d_model: 64,
                n_heads: 4,
                n_layers: 2,
                save_path: "checkpoints/cpu_smoke".to_string(),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

pub fn default_infer_dtype() -> FloatDType {
    if cfg!(feature = "cuda") {
        FloatDType::BF16
    } else if cfg!(any(feature = "metal", feature = "wgpu")) {
        FloatDType::F16
    } else {
        FloatDType::F32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferPrecision {
    F16,
    Bf16,
    F32,
}

impl InferPrecision {
    pub const fn to_burn_dtype(self) -> FloatDType {
        match self {
            Self::F16 => FloatDType::F16,
            Self::Bf16 => FloatDType::BF16,
            Self::F32 => FloatDType::F32,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

impl std::str::FromStr for InferPrecision {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        match spec.to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            other => Err(format!(
                "invalid value for --precision: `{other}` (expected f16, bf16, or f32)"
            )),
        }
    }
}

pub fn parse_precision_dtype(spec: &str) -> Result<FloatDType, String> {
    spec.parse::<InferPrecision>()
        .map(InferPrecision::to_burn_dtype)
}

pub fn argmax_masked(log_probs_row: &[f32], mask_row: &[f32]) -> usize {
    let mut best_i: Option<usize> = None;
    let mut first_legal: Option<usize> = None;
    let mut best_v = f32::NEG_INFINITY;
    for (i, (&lp, &m)) in log_probs_row.iter().zip(mask_row.iter()).enumerate() {
        if m > 0.5 {
            if first_legal.is_none() {
                first_legal = Some(i);
            }
            if lp.is_finite() && lp > best_v {
                best_v = lp;
                best_i = Some(i);
            }
        }
    }
    best_i.or(first_legal).unwrap_or(IDX_DECLARE_END)
}

// ============================================================================
// Paired-Seat Evaluation & Held-Out Generalization Suite
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct GeneralizationReport {
    pub meta_wr: f32,
    pub mutated_meta_wr: f32,
    pub unseen_synergy_wr: f32,
}

/// Evaluate an inference model (`RetaimNet`, `RetaimNetV7`, or `LoadedModel`) on a specific `DeckPool`
/// using paired-seat duplicate matches (games `2*k` and `2*k+1` play identical matchups & RNG seeds
/// from opposite seats), compacting GPU batches strictly to active model-turn games.
pub fn evaluate_net_with_pool<M: BurnSearchModel>(
    net: &M,
    infer_device: &Device,
    vs_search: bool,
    num_games: usize,
    search_depth: u8,
    deck_pool: &DeckPool,
) -> f32 {
    evaluate_net_with_pool_eval(
        &DirectEvaluator(net, infer_device),
        vs_search,
        num_games,
        search_depth,
        deck_pool,
    )
}

pub fn evaluate_net_with_pool_eval<E: SearchEvaluator>(
    eval: &E,
    vs_search: bool,
    num_games: usize,
    search_depth: u8,
    deck_pool: &DeckPool,
) -> f32 {
    if num_games == 0 {
        return 0.0;
    }
    let mut env = RustBatchEnv::paired_eval(
        num_games,
        if vs_search { 99991 } else { 77773 },
        deck_pool.clone(),
    );
    evaluate_net_with_env(eval, vs_search, num_games, search_depth, &mut env)
}

fn evaluate_net_with_env<E: SearchEvaluator>(
    eval: &E,
    vs_search: bool,
    num_games: usize,
    search_depth: u8,
    env: &mut RustBatchEnv,
) -> f32 {
    let mut step_out = StepBatchOut::new(num_games);
    env.encode_all_into(&mut step_out);
    let mut finished = vec![false; num_games];
    let mut opp_need_search = vec![false; num_games];
    let mut model_indices = Vec::with_capacity(num_games);
    let mut compact_obs = Vec::with_capacity(num_games * ACTOR_OBS_DIM);
    let mut compact_tok = Vec::with_capacity(num_games * NUM_ENTITY_TOKENS);
    let mut compact_eq = Vec::with_capacity(num_games * CHAR_EQUIP_SLOTS);
    let mut compact_md = Vec::with_capacity(num_games * MY_DECK_SLOTS);
    let mut compact_msk = Vec::with_capacity(num_games * ACTION_SPACE_SIZE);
    let mut chosen = vec![IDX_DECLARE_END; num_games];
    let mut wins = 0usize;
    let mut s0_wins = 0usize;
    let mut s1_wins = 0usize;
    let mut s0_games = 0usize;
    let mut s1_games = 0usize;
    let mut rng = MinStdRng::new(12345);
    let mut valid_scratch = [0usize; ACTION_SPACE_SIZE];

    for _ in 0..1200 {
        if finished.iter().all(|&f| f) {
            break;
        }
        model_indices.clear();
        for i in 0..num_games {
            let model_seat = (i % 2) as u8;
            let active = !finished[i];
            let is_model = active && step_out.next_actors[i] == model_seat;
            if is_model {
                model_indices.push(i);
            }
            opp_need_search[i] = active && !is_model;
        }

        let lp_vec: Vec<f32> = if !model_indices.is_empty() {
            let mb = model_indices.len();
            compact_obs.clear();
            compact_tok.clear();
            compact_eq.clear();
            compact_md.clear();
            compact_msk.clear();
            for &i in &model_indices {
                compact_obs.extend_from_slice(
                    &step_out.actor_obs[i * ACTOR_OBS_DIM..(i + 1) * ACTOR_OBS_DIM],
                );
                compact_tok.extend_from_slice(
                    &step_out.token_ids[i * NUM_ENTITY_TOKENS..(i + 1) * NUM_ENTITY_TOKENS],
                );
                compact_eq.extend_from_slice(
                    &step_out.char_equip_ids[i * CHAR_EQUIP_SLOTS..(i + 1) * CHAR_EQUIP_SLOTS],
                );
                compact_md.extend_from_slice(
                    &step_out.my_deck_ids[i * MY_DECK_SLOTS..(i + 1) * MY_DECK_SLOTS],
                );
                compact_msk.extend_from_slice(
                    &step_out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE],
                );
            }
            eval.eval_leaves_deck(
                &compact_obs,
                &compact_tok,
                &compact_eq,
                Some(&compact_md),
                &compact_msk,
                mb,
            )
        } else {
            Vec::new()
        };

        let search_acts = if vs_search && opp_need_search.iter().any(|&b| b) {
            env.search_actions_masked(search_depth, &opp_need_search)
        } else {
            Vec::new()
        };

        let mut model_pos = 0usize;
        for (i, slot) in chosen.iter_mut().enumerate() {
            if finished[i] {
                *slot = IDX_DECLARE_END;
                continue;
            }
            let model_seat = (i % 2) as u8;
            let mrow =
                &step_out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
            if step_out.next_actors[i] == model_seat {
                let row_start = model_pos * LEAVES_STRIDE;
                let lrow = &lp_vec[row_start..row_start + ACTION_SPACE_SIZE];
                model_pos += 1;
                *slot = argmax_masked(lrow, mrow);
            } else if vs_search {
                *slot = search_acts[i];
            } else {
                let mut vlen = 0usize;
                for (a, &m) in mrow.iter().enumerate() {
                    if m > 0.5 {
                        valid_scratch[vlen] = a;
                        vlen += 1;
                    }
                }
                *slot = if vlen == 0 {
                    IDX_DECLARE_END
                } else {
                    valid_scratch[rng.next_bound(vlen)]
                };
            }
        }

        env.step_batch_into(&chosen, &mut step_out);
        for (i, fin) in finished.iter_mut().enumerate() {
            if step_out.dones[i] && !*fin {
                *fin = true;
                let won = step_out.winners[i] == (i % 2) as u8;
                if i % 2 == 0 {
                    s0_games += 1;
                    if won {
                        s0_wins += 1;
                    }
                } else {
                    s1_games += 1;
                    if won {
                        s1_wins += 1;
                    }
                }
                if won {
                    wins += 1;
                }
            }
        }
    }

    if vs_search && s0_games > 0 && s1_games > 0 {
        println!(
            "  [Eval Split] vsSearch(d={search_depth}) Seat0={:.1}% ({s0_wins}/{s0_games}) | Seat1={:.1}% ({s1_wins}/{s1_games})",
            (s0_wins as f32 / s0_games as f32) * 100.0,
            (s1_wins as f32 / s1_games as f32) * 100.0,
        );
    }
    (wins as f32) / (num_games as f32)
}

/// Run the 3-split held-out generalization eval (`meta`, `mutated-meta`, `unseen-synergy`)
/// using paired-seat duplicate matches.
pub fn evaluate_generalization_suite<M: BurnSearchModel>(
    net: &M,
    infer_device: &Device,
    deck_pool: &DeckPool,
    games_per_split: usize,
    vs_search: bool,
    search_depth: u8,
) -> GeneralizationReport {
    evaluate_generalization_suite_eval(
        &DirectEvaluator(net, infer_device),
        deck_pool,
        games_per_split,
        vs_search,
        search_depth,
    )
}

pub fn evaluate_generalization_suite_eval<E: SearchEvaluator>(
    eval: &E,
    deck_pool: &DeckPool,
    games_per_split: usize,
    vs_search: bool,
    search_depth: u8,
) -> GeneralizationReport {
    let games = games_per_split.max(2) & !1; // even for paired-seat duplicates
    let mutated_pool = build_mutated_meta_pool(deck_pool, 314_159);
    let unseen_pool = build_unseen_synergy_pool(16, 271_828);
    GeneralizationReport {
        meta_wr: evaluate_net_with_pool_eval(eval, vs_search, games, search_depth, deck_pool),
        mutated_meta_wr: evaluate_net_with_pool_eval(
            eval,
            vs_search,
            games,
            search_depth,
            &mutated_pool,
        ),
        unseen_synergy_wr: evaluate_net_with_pool_eval(
            eval,
            vs_search,
            games,
            search_depth,
            &unseen_pool,
        ),
    }
}

// ============================================================================
// Checkpoint Loading & Metadata Validation
// ============================================================================

pub(crate) fn ckpt_stem(path: &str) -> &str {
    path.strip_suffix(".safetensors")
        .or_else(|| path.strip_suffix(".bpk"))
        .or_else(|| path.strip_suffix(".mpk"))
        .unwrap_or(path)
}

#[cfg(test)]
pub fn save_checkpoint(net: &RetaimNet, path: &str) {
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!(
            "[warn] failed to create checkpoint dir {}: {e}",
            parent.display()
        );
    }
    let (tmp_file, final_file) = if let Some(stem) = path.strip_suffix(".bpk") {
        (format!("{stem}.tmp.bpk"), path.to_string())
    } else if let Some(stem) = path.strip_suffix(".mpk") {
        (format!("{stem}.tmp.mpk"), path.to_string())
    } else {
        (format!("{path}.tmp.bpk"), format!("{path}.bpk"))
    };
    net.clone()
        .save_file(&tmp_file)
        .expect("failed to save Burn checkpoint");
    std::fs::rename(&tmp_file, &final_file).unwrap_or_else(|e| {
        panic!("failed to atomically rename checkpoint {tmp_file} -> {final_file}: {e}")
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedV7Meta {
    pub use_sheaf_bus: bool,
    pub use_r0_hypernet: bool,
    pub use_sheaf_sdpa: bool,
    pub use_mini_evoformer: bool,
    pub use_adt_modes: bool,
    pub use_structured_heads: bool,
    pub bus_channels: usize,
    pub r0_d_model: usize,
    pub r0_n_heads: usize,
    pub r0_n_layers: usize,
    pub adt_num_modes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedV9Meta {
    pub use_gts_ir_net: bool,
    pub use_block_attnres: bool,
    pub attnres_groups: usize,
    pub use_full_bus96: bool,
    pub use_r0_deck_compiler: bool,
    pub use_adt_modes: bool,
    pub bus_channels: usize,
    pub r0_d_model: usize,
    pub r0_n_heads: usize,
    pub r0_n_layers: usize,
    pub adt_num_modes: usize,
    pub id_soft_cap_radius: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedArchCfg {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub use_relu_sq: bool,
    pub ffn_mult: usize,
    pub actor_h3_blocks: usize,
    pub critic_h3_blocks: usize,
    pub v7: Option<SavedV7Meta>,
    pub v9: Option<SavedV9Meta>,
}

/// Fallible loader returning the full [`SavedArchCfg`] with fail-closed `vocab_hash` and
/// v6.0-final / v7.0 metadata validation for `.safetensors` checkpoints.
pub fn try_load_meta_net_cfg(ckpt_path: &str) -> Result<Option<SavedArchCfg>, String> {
    let expected_hash = format!("{VOCAB_HASH:#018x}");
    let raw_stem = ckpt_stem(ckpt_path);
    let stem = raw_stem.strip_suffix(".ema").unwrap_or(raw_stem);

    let st_candidate = if ckpt_path.ends_with(".safetensors") {
        Some(std::path::PathBuf::from(ckpt_path))
    } else {
        let p = std::path::PathBuf::from(format!("{raw_stem}.safetensors"));
        p.exists().then_some(p)
    };
    if let Some(st_path) = st_candidate {
        let hdr = read_safetensors_header(&st_path)?;
        let meta = safetensors_metadata(&hdr);
        if meta.get("arch").is_some_and(|a| a == ARCH_V9_NAME) {
            let v9_cfg =
                RetaimNetV9Config::from_safetensors_meta(&meta, &st_path.to_string_lossy())?;
            return Ok(Some(SavedArchCfg {
                d_model: v9_cfg.d_model,
                n_heads: v9_cfg.n_heads,
                n_layers: v9_cfg.n_layers,
                use_relu_sq: v9_cfg.use_relu_sq,
                ffn_mult: v9_cfg.ffn_mult,
                actor_h3_blocks: v9_cfg.actor_h3_blocks,
                critic_h3_blocks: v9_cfg.critic_h3_blocks,
                v7: None,
                v9: Some(SavedV9Meta {
                    use_gts_ir_net: v9_cfg.use_gts_ir_net,
                    use_block_attnres: v9_cfg.use_block_attnres,
                    attnres_groups: v9_cfg.attnres_groups,
                    use_full_bus96: v9_cfg.use_full_bus96,
                    use_r0_deck_compiler: v9_cfg.use_r0_deck_compiler,
                    use_adt_modes: v9_cfg.use_adt_modes,
                    bus_channels: v9_cfg.bus_channels,
                    r0_d_model: v9_cfg.r0_d_model,
                    r0_n_heads: v9_cfg.r0_n_heads,
                    r0_n_layers: v9_cfg.r0_n_layers,
                    adt_num_modes: v9_cfg.adt_num_modes,
                    id_soft_cap_radius: v9_cfg.id_soft_cap_radius,
                }),
            }));
        }
        if meta.get("arch").is_some_and(|a| a == ARCH_V7_NAME) {
            let v7_cfg =
                RetaimNetV7Config::from_safetensors_meta(&meta, &st_path.to_string_lossy())?;
            return Ok(Some(SavedArchCfg {
                d_model: v7_cfg.d_model,
                n_heads: v7_cfg.n_heads,
                n_layers: v7_cfg.n_layers,
                use_relu_sq: v7_cfg.use_relu_sq,
                ffn_mult: v7_cfg.ffn_mult,
                actor_h3_blocks: v7_cfg.actor_h3_blocks,
                critic_h3_blocks: v7_cfg.critic_h3_blocks,
                v7: Some(SavedV7Meta {
                    use_sheaf_bus: v7_cfg.use_sheaf_bus,
                    use_r0_hypernet: v7_cfg.use_r0_hypernet,
                    use_sheaf_sdpa: v7_cfg.use_sheaf_sdpa,
                    use_mini_evoformer: v7_cfg.use_mini_evoformer,
                    use_adt_modes: v7_cfg.use_adt_modes,
                    use_structured_heads: v7_cfg.use_structured_heads,
                    bus_channels: v7_cfg.bus_channels,
                    r0_d_model: v7_cfg.r0_d_model,
                    r0_n_heads: v7_cfg.r0_n_heads,
                    r0_n_layers: v7_cfg.r0_n_layers,
                    adt_num_modes: v7_cfg.adt_num_modes,
                }),
                v9: None,
            }));
        }
        if let Some(sh) = meta.get("vocab_hash")
            && sh != &expected_hash
        {
            return Err(format!(
                "safetensors {} vocab_hash mismatch (saved={sh} vs current={expected_hash})",
                st_path.display()
            ));
        }
        if let (Some(d), Some(h), Some(l)) = (
            meta.get("d_model").and_then(|s| s.parse::<usize>().ok()),
            meta.get("n_heads").and_then(|s| s.parse::<usize>().ok()),
            meta.get("n_layers").and_then(|s| s.parse::<usize>().ok()),
        ) {
            let use_relu_sq = meta
                .get("use_relu_sq")
                .is_some_and(|s| matches!(s.as_str(), "true" | "1" | "True"));
            let is_v6_final = meta.get("arch").is_some_and(|a| a == ARCH_NAME);
            let parse_opt = |key: &str, default_val: usize| -> Result<usize, String> {
                match meta.get(key) {
                    Some(raw) => raw.parse::<usize>().map_err(|_| {
                        format!(
                            "safetensors {} invalid `{key}` metadata `{raw}`",
                            st_path.display()
                        )
                    }),
                    None if is_v6_final => Err(format!(
                        "safetensors {} missing required `{key}` metadata for arch `{ARCH_NAME}`",
                        st_path.display()
                    )),
                    None => Ok(default_val),
                }
            };
            let ffn_mult = parse_opt("ffn_mult", 2)?;
            if ffn_mult < 1 {
                return Err(format!(
                    "safetensors {} invalid `ffn_mult`={ffn_mult} (must be >= 1)",
                    st_path.display()
                ));
            }
            let actor_h3_blocks = parse_opt("actor_h3_blocks", 0)?;
            let critic_h3_blocks = parse_opt("critic_h3_blocks", 1)?;
            return Ok(Some(SavedArchCfg {
                d_model: d,
                n_heads: h,
                n_layers: l,
                use_relu_sq,
                ffn_mult,
                actor_h3_blocks,
                critic_h3_blocks,
                v7: None,
                v9: None,
            }));
        }
    }

    let state_path = format!("{stem}.state.json");
    if let Ok(raw) = std::fs::read_to_string(&state_path)
        && let Ok(st) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let ac = &st["arch_cfg"];
        if let (Some(d), Some(h), Some(l)) = (
            ac["d_model"].as_u64(),
            ac["n_heads"].as_u64(),
            ac["n_layers"].as_u64(),
        ) {
            let saved_hash = ac["vocab_hash"]
                .as_str()
                .or_else(|| st["vocab_hash"].as_str());
            if let Some(sh) = saved_hash
                && sh != expected_hash
            {
                eprintln!(
                    "[warn] checkpoint {state_path} vocab_hash mismatch (saved={sh} vs current={expected_hash})"
                );
            }
            let use_relu_sq = ac["use_relu_sq"].as_bool().unwrap_or(false);
            let ffn_mult = ac["ffn_mult"].as_u64().unwrap_or(2) as usize;
            if ffn_mult < 1 {
                return Err(format!(
                    "checkpoint {state_path} invalid `ffn_mult`={ffn_mult} (must be >= 1)"
                ));
            }
            let actor_h3_blocks = ac["actor_h3_blocks"].as_u64().unwrap_or(0) as usize;
            let critic_h3_blocks = ac["critic_h3_blocks"].as_u64().unwrap_or(1) as usize;
            return Ok(Some(SavedArchCfg {
                d_model: d as usize,
                n_heads: h as usize,
                n_layers: l as usize,
                use_relu_sq,
                ffn_mult,
                actor_h3_blocks,
                critic_h3_blocks,
                v7: None,
                v9: None,
            }));
        }
    }

    let meta_path = format!("{stem}.meta.json");
    if let Ok(raw) = std::fs::read_to_string(&meta_path)
        && let Ok(mt) = serde_json::from_str::<serde_json::Value>(&raw)
        && let (Some(d), Some(h), Some(l)) = (
            mt["d_model"].as_u64(),
            mt["n_heads"].as_u64(),
            mt["n_layers"].as_u64(),
        )
    {
        if let Some(sh) = mt["vocab_hash"].as_str()
            && sh != expected_hash
        {
            eprintln!(
                "[warn] checkpoint {meta_path} vocab_hash mismatch (saved={sh} vs current={expected_hash})"
            );
        }
        let use_relu_sq = mt["use_relu_sq"].as_bool().unwrap_or(false);
        let ffn_mult = mt["ffn_mult"].as_u64().unwrap_or(2) as usize;
        if ffn_mult < 1 {
            return Err(format!(
                "checkpoint {meta_path} invalid `ffn_mult`={ffn_mult} (must be >= 1)"
            ));
        }
        let actor_h3_blocks = mt["actor_h3_blocks"].as_u64().unwrap_or(0) as usize;
        let critic_h3_blocks = mt["critic_h3_blocks"].as_u64().unwrap_or(1) as usize;
        return Ok(Some(SavedArchCfg {
            d_model: d as usize,
            n_heads: h as usize,
            n_layers: l as usize,
            use_relu_sq,
            ffn_mult,
            actor_h3_blocks,
            critic_h3_blocks,
            v7: None,
            v9: None,
        }));
    }
    Ok(None)
}

pub fn load_meta_net_cfg(ckpt_path: &str) -> Option<SavedArchCfg> {
    try_load_meta_net_cfg(ckpt_path).unwrap_or_else(|e| panic!("{e}"))
}

/// Fallible version returning `(d_model, n_heads, n_layers, use_relu_sq)` (used by fail-closed
/// KOTH hot-reload; `inference.rs` loads v6.0-final H3/FFN fields from metadata automatically).
pub fn try_load_meta_arch_cfg(
    ckpt_path: &str,
) -> Result<Option<(usize, usize, usize, bool)>, String> {
    Ok(
        try_load_meta_net_cfg(ckpt_path)?
            .map(|a| (a.d_model, a.n_heads, a.n_layers, a.use_relu_sq)),
    )
}

pub fn load_checkpoint(cfg: &RetaimNetConfig, path: &str, device: &Device) -> RetaimNet {
    let st_path = if path.ends_with(".safetensors") {
        Some(path.to_string())
    } else {
        let candidate = format!("{}.safetensors", ckpt_stem(path));
        Path::new(&candidate).exists().then_some(candidate)
    };
    if let Some(ref sp) = st_path {
        return cfg
            .init(device)
            .load_safetensors(sp, FloatDType::F32)
            .unwrap_or_else(|e| panic!("failed to load safetensors checkpoint {sp}: {e}"));
    }
    cfg.init(device).load_file(path)
}

/// Load a checkpoint for live inference (`eval` / `bot` / `arena` / `koth`), casting to
/// `precision_override` (`"f16" | "bf16" | "f32"` via [`parse_precision_dtype`]) or the backend
/// default (`BF16` on `cuda`, `F16` on `metal`/`wgpu`, and `F32` on `flex`/`amx`).
pub fn load_checkpoint_for_inference(
    cfg: &RetaimNetConfig,
    path: &str,
    device: &Device,
    precision_override: Option<&str>,
) -> RetaimNet {
    let target_dtype = match precision_override {
        Some(spec) => parse_precision_dtype(spec).unwrap_or_else(|e| panic!("{e}")),
        None => default_infer_dtype(),
    };
    let st_path = if path.ends_with(".safetensors") {
        Some(path.to_string())
    } else {
        let candidate = format!("{}.safetensors", ckpt_stem(path));
        Path::new(&candidate).exists().then_some(candidate)
    };
    if let Some(ref sp) = st_path {
        return cfg
            .init(device)
            .load_safetensors(sp, target_dtype)
            .unwrap_or_else(|e| panic!("failed to load safetensors checkpoint {sp}: {e}"));
    }
    let net = load_checkpoint(cfg, path, device);
    net.cast_float_dtype(target_dtype)
}

/// Auto-dispatched model configuration resolved from checkpoint metadata + CLI flags.
#[derive(Clone, Debug)]
pub enum ResolvedModelConfig {
    V6(RetaimNetConfig),
    V7(RetaimNetV7Config),
    V9(RetaimNetV9Config),
}

/// Load a `v6`, `v7`, or `v9` checkpoint for live inference (`eval` / `bot` / `arena` / `koth`),
/// auto-dispatching based on [`ResolvedModelConfig`].
pub fn load_model_for_inference(
    cfg: &ResolvedModelConfig,
    path: &str,
    device: &Device,
    precision_override: Option<&str>,
) -> LoadedModel {
    match cfg {
        ResolvedModelConfig::V6(v6_cfg) => LoadedModel::v6(load_checkpoint_for_inference(
            v6_cfg,
            path,
            device,
            precision_override,
        )),
        ResolvedModelConfig::V7(v7_cfg) => {
            let target_dtype = match precision_override {
                Some(spec) => parse_precision_dtype(spec).unwrap_or_else(|e| panic!("{e}")),
                None => default_infer_dtype(),
            };
            let sp = if path.ends_with(".safetensors") {
                path.to_string()
            } else {
                format!("{}.safetensors", ckpt_stem(path))
            };
            let net = v7_cfg
                .init(device)
                .load_safetensors(&sp, target_dtype)
                .unwrap_or_else(|e| panic!("failed to load v7 safetensors checkpoint {sp}: {e}"));
            LoadedModel::v7(net)
        }
        ResolvedModelConfig::V9(v9_cfg) => {
            let target_dtype = match precision_override {
                Some(spec) => parse_precision_dtype(spec).unwrap_or_else(|e| panic!("{e}")),
                None => default_infer_dtype(),
            };
            let sp = if path.ends_with(".safetensors") {
                path.to_string()
            } else {
                format!("{}.safetensors", ckpt_stem(path))
            };
            let net = v9_cfg
                .init(device)
                .load_safetensors(&sp, target_dtype)
                .unwrap_or_else(|e| panic!("failed to load v9 safetensors checkpoint {sp}: {e}"));
            LoadedModel::v9(net)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_save_checkpoint_roundtrip_leaves_no_tmp() {
        let device = Device::default();
        let net_cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let net = net_cfg.init(&device);
        let dir = std::env::temp_dir().join(format!("retaim_atomic_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stem = dir.join("model");
        let stem_str = stem.to_str().unwrap();

        save_checkpoint(&net, stem_str);
        assert!(dir.join("model.bpk").exists());
        assert!(!dir.join("model.tmp.bpk").exists());
        let _reloaded = load_checkpoint(&net_cfg, stem_str, &device);

        let rnad_path = dir.join("model.rnad.mpk");
        let rnad_str = rnad_path.to_str().unwrap();
        save_checkpoint(&net, rnad_str);
        assert!(rnad_path.exists());
        assert!(!dir.join("model.rnad.tmp.mpk").exists());
        let _reloaded_rnad = load_checkpoint(&net_cfg, rnad_str, &device);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
