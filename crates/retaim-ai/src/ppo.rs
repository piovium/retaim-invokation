// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v2 Pure-Rust Self-Play R-NaD + PPO + Win-Rate-Weighted PFSP League trainer on Burn 0.22,
// heavily optimized for Apple Silicon M4 Metal + CubeCL Fusion (and NVIDIA CUDA):
// - GPU-side Gumbel-Max categorical sampling -> single packed `[N, 3]` GPU->CPU readback per step
//   (cuts Metal command-buffer syncs from 4 -> 1 and memory transfer by ~70x)
// - Whole-rollout GPU-resident batch + GPU `select()` minibatching (eliminates per-minibatch uploads)
// - 100% GPU-resident DeepNash R-NaD reference policy `pi_reg` (zero CPU roundtrip)
// - Zero mid-update `into_scalar()` GPU stalls (single readback only on logged updates)
// - AlphaStar win-rate-weighted PFSP league + clipped value loss + cosine LR + checkpoint resume.

use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Distribution, FloatDType};
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::cards::CORE_REGISTRY;
use retaim_core::deck_pool::DeckPool;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM};
use retaim_core::rng::MinStdRng;

const UPSTREAM_TOML: &str = include_str!("../../../UPSTREAM.toml");

use crate::model::{RetaimNet, RetaimNetConfig};
use crate::vec_env::{RustBatchEnv, StepBatchOut};

#[derive(Clone, Debug)]
pub struct PpoConfig {
    pub num_envs: usize,
    pub rollout_steps: usize,
    pub total_updates: usize,
    pub minibatch_size: usize,
    pub ppo_epochs: usize,
    pub lr: f64,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_coef: f32,
    pub ent_coef: f32,
    pub vf_coef: f32,
    pub belief_coef: f32,
    /// DeepNash R-NaD KL regularization weight against reference policy `pi_reg` (0.0 disables).
    pub rnad_eta: f32,
    /// How often (in updates) to sync `pi_reg <- pi_theta`.
    pub rnad_sync_every: usize,
    pub hp_shaping: f32,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub pfsp_pool_size: usize,
    pub pfsp_snapshot_every: usize,
    pub log_every: usize,
    pub eval_every: usize,
    pub save_every: usize,
    pub save_path: String,
    /// Optional checkpoint path stem to resume training weights from.
    pub resume_path: Option<String>,
    /// Deck pool source (`None` / `"v7.3"` -> latest embedded `decks/meta.toml`, `"classic"` -> 8 classic Meta decks, or TOML file path).
    pub decks_path: Option<String>,
    /// Fraction `[0.0, 1.0]` of training episodes using Synergy-Aware General Decks from all 149 verified characters.
    pub mix_random: f32,
    /// Rollout & frozen R-NaD inference precision (`F16` / `BF16` / `F32`; optimizer weights remain FP32).
    pub infer_dtype: FloatDType,
    pub seed: u32,
}

pub fn default_infer_dtype() -> FloatDType {
    if cfg!(any(feature = "metal", feature = "cuda")) {
        FloatDType::F16
    } else {
        FloatDType::F32
    }
}

pub fn parse_precision_dtype(spec: &str) -> FloatDType {
    match spec.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "half" => FloatDType::F16,
        "bf16" | "bfloat16" => FloatDType::BF16,
        _ => FloatDType::F32,
    }
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            num_envs: 64,
            rollout_steps: 64,
            total_updates: 100,
            minibatch_size: 512,
            ppo_epochs: 3,
            lr: 3e-4,
            gamma: 0.995,
            gae_lambda: 0.95,
            clip_coef: 0.2,
            ent_coef: 0.015,
            vf_coef: 0.5,
            belief_coef: 0.25,
            rnad_eta: 0.02,
            rnad_sync_every: 25,
            hp_shaping: 0.015,
            d_model: 128,
            n_heads: 4,
            n_layers: 3,
            pfsp_pool_size: 8,
            pfsp_snapshot_every: 15,
            log_every: 5,
            eval_every: 20,
            save_every: 20,
            save_path: "checkpoints/burn_latest".to_string(),
            resume_path: None,
            decks_path: None,
            mix_random: 0.30,
            infer_dtype: default_infer_dtype(),
            seed: 42,
        }
    }
}

impl PpoConfig {
    /// Apply hardware-tuned preset defaults (`m4`, `m4-pro`, `l4`, `cpu`).
    pub fn from_preset(preset: &str) -> Self {
        match preset {
            // Apple M4 (10-core CPU + 10-core Metal GPU, unified memory)
            "m4" => Self {
                num_envs: 128,
                rollout_steps: 64,
                total_updates: 2000,
                minibatch_size: 1024,
                ppo_epochs: 3,
                d_model: 128,
                n_heads: 4,
                n_layers: 3,
                rnad_eta: 0.02,
                rnad_sync_every: 25,
                log_every: 10,
                eval_every: 100,
                save_every: 100,
                save_path: "checkpoints/m4_sota_v2".to_string(),
                ..Self::default()
            },
            // Apple M4 Pro / Max (12-16 core CPU + 20-40 core Metal GPU)
            "m4-pro" => Self {
                num_envs: 256,
                rollout_steps: 64,
                total_updates: 4000,
                minibatch_size: 2048,
                ppo_epochs: 3,
                d_model: 192,
                n_heads: 6,
                n_layers: 4,
                rnad_eta: 0.02,
                rnad_sync_every: 35,
                log_every: 10,
                eval_every: 100,
                save_every: 100,
                save_path: "checkpoints/m4_pro_sota_v2".to_string(),
                ..Self::default()
            },
            // GCP Spot NVIDIA L4 (`g2-standard-8` / `g2-standard-16`)
            "l4" => Self {
                num_envs: 1024,
                rollout_steps: 128,
                total_updates: 2500,
                minibatch_size: 4096,
                ppo_epochs: 3,
                d_model: 256,
                n_heads: 8,
                n_layers: 5,
                rnad_eta: 0.02,
                rnad_sync_every: 50,
                log_every: 5,
                eval_every: 100,
                save_every: 100,
                save_path: "checkpoints/gcp_l4_sota_v2".to_string(),
                ..Self::default()
            },
            // Lightweight CPU smoke preset
            "cpu" => Self {
                num_envs: 32,
                rollout_steps: 32,
                total_updates: 30,
                minibatch_size: 256,
                ppo_epochs: 2,
                d_model: 64,
                n_heads: 4,
                n_layers: 2,
                log_every: 5,
                eval_every: 15,
                save_every: 15,
                save_path: "checkpoints/cpu_smoke".to_string(),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

struct PfspEntry {
    net: RetaimNet,
    self_wins: f32,
    games: f32,
}

impl PfspEntry {
    fn new(net: RetaimNet) -> Self {
        Self {
            net,
            self_wins: 1.0,
            games: 2.0,
        }
    }

    /// AlphaStar PFSP priority weight: `(1 - win_rate)^2 + floor` so hardest opponents are sampled most.
    #[inline]
    fn priority(&self) -> f32 {
        let wr = (self.self_wins / self.games.max(1.0)).clamp(0.0, 1.0);
        let diff = 1.0 - wr;
        diff * diff + 0.05
    }
}

fn select_pfsp_idx(pool: &VecDeque<PfspEntry>, rng: &mut MinStdRng) -> Option<usize> {
    if pool.is_empty() {
        return None;
    }
    let total_w: f32 = pool.iter().map(PfspEntry::priority).sum();
    let u = (rng.next_u32() as f32 / 2_147_483_647.0) * total_w;
    let mut acc = 0.0f32;
    for (idx, entry) in pool.iter().enumerate() {
        acc += entry.priority();
        if acc >= u {
            return Some(idx);
        }
    }
    Some(pool.len() - 1)
}

/// GPU-side Gumbel-Max categorical sampler: keeps all `[B, ACTION_SPACE_SIZE]` logits on Metal/CUDA
/// and returns compact `(chosen_action_f32 [B, 1], chosen_log_prob [B, 1])`.
#[inline]
fn sample_gumbel_on_device(
    log_probs: Tensor<2>,
    mask: Tensor<2>,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let dims = log_probs.dims();
    let u = Tensor::<2>::random(dims, Distribution::Uniform(1e-6, 1.0 - 1e-6), device);
    let gumbel = -(-u.log()).log();
    let penalty = mask.sub_scalar(1.0f32).mul_scalar(1e9f32);
    let act_idx = (log_probs.clone() + gumbel + penalty).argmax(1); // [B, 1] Int
    let chosen_lp = log_probs.gather(1, act_idx.clone()); // [B, 1] Float
    (act_idx.float(), chosen_lp)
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
    best_i.or(first_legal).unwrap_or(57)
}

/// Resolve a CLI `--decks` option into a loaded `DeckPool`.
pub fn resolve_deck_pool(spec: Option<&str>) -> DeckPool {
    match spec {
        None | Some("v7.3") | Some("latest") => DeckPool::builtin_v73(),
        Some("classic") => DeckPool::classic_meta(),
        Some(path) => DeckPool::from_file(CORE_REGISTRY, Path::new(path))
            .unwrap_or_else(|e| panic!("failed to load --decks {path}: {e}")),
    }
}

/// Evaluate an inference `RetaimNet` on a specific `DeckPool`.
pub fn evaluate_net_with_pool(
    net: &RetaimNet,
    infer_device: &Device,
    vs_search: bool,
    num_games: usize,
    search_depth: u8,
    deck_pool: &DeckPool,
) -> f32 {
    if num_games == 0 {
        return 0.0;
    }
    let mut env = RustBatchEnv::with_decks(
        num_games,
        if vs_search { 99991 } else { 77773 },
        0.0,
        deck_pool.clone(),
        0.0,
    );
    let mut step_out = StepBatchOut::new(num_games);
    env.reset_all_into(&mut step_out);
    let mut finished = vec![false; num_games];
    let mut opp_need_search = vec![false; num_games];
    let mut chosen = vec![57usize; num_games];
    let mut wins = 0usize;
    let mut rng = MinStdRng::new(12345);
    let mut valid_scratch = [0usize; ACTION_SPACE_SIZE];

    for _ in 0..1200 {
        if finished.iter().all(|&f| f) {
            break;
        }
        let mut any_model_turn = false;
        for i in 0..num_games {
            let model_seat = (i % 2) as u8;
            let active = !finished[i];
            let is_model = active && step_out.next_actors[i] == model_seat;
            any_model_turn |= is_model;
            opp_need_search[i] = active && !is_model;
        }

        let lp_vec: Vec<f32> = if any_model_turn {
            let obs_t = Tensor::<1>::from_data(step_out.actor_obs.as_slice(), infer_device)
                .reshape([num_games, ACTOR_OBS_DIM]);
            let tok_t = Tensor::<1, Int>::from_data(step_out.token_ids.as_slice(), infer_device)
                .reshape([num_games, NUM_ENTITY_TOKENS]);
            let msk_t = Tensor::<1>::from_data(step_out.action_mask_f32.as_slice(), infer_device)
                .reshape([num_games, ACTION_SPACE_SIZE]);
            let (lp_t, _) = net.forward_policy(obs_t, tok_t, msk_t);
            lp_t.into_data().try_to_vec().unwrap()
        } else {
            Vec::new()
        };

        let search_acts = if vs_search && opp_need_search.iter().any(|&b| b) {
            env.search_actions_masked(search_depth, &opp_need_search)
        } else {
            Vec::new()
        };

        for (i, slot) in chosen.iter_mut().enumerate() {
            if finished[i] {
                *slot = 57;
                continue;
            }
            let model_seat = (i % 2) as u8;
            let mrow =
                &step_out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
            if step_out.next_actors[i] == model_seat {
                let lrow = &lp_vec[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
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
                    57
                } else {
                    valid_scratch[rng.next_bound(vlen)]
                };
            }
        }

        env.step_batch_into(&chosen, &mut step_out);
        for (i, fin) in finished.iter_mut().enumerate() {
            if step_out.dones[i] && !*fin {
                *fin = true;
                if step_out.winners[i] == (i % 2) as u8 {
                    wins += 1;
                }
            }
        }
    }

    (wins as f32) / (num_games as f32)
}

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
    net.clone()
        .save_file(path)
        .expect("failed to save Burn checkpoint");
}

fn parse_upstream_field(key: &str) -> String {
    UPSTREAM_TOML
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once('='))
        .find(|(k, _)| k.trim() == key)
        .map(|(_, v)| v.trim().trim_matches('"').to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn save_checkpoint_with_meta(
    net: &RetaimNet,
    cfg: &PpoConfig,
    pool: &DeckPool,
    updates_done: usize,
) {
    save_checkpoint(net, &cfg.save_path);
    let meta = serde_json::json!({
        "upstream_commit": parse_upstream_field("commit"),
        "gi_version": parse_upstream_field("gi_version"),
        "decks_source": pool.source,
        "num_decks": pool.len(),
        "mix_random": cfg.mix_random,
        "updates": updates_done,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "rnad_eta": cfg.rnad_eta,
    });
    let stem = cfg.save_path.strip_suffix(".mpk").unwrap_or(&cfg.save_path);
    let meta_path = format!("{stem}.meta.json");
    if let Ok(pretty) = serde_json::to_string_pretty(&meta)
        && let Err(e) = std::fs::write(&meta_path, pretty)
    {
        eprintln!("[warn] failed to write checkpoint metadata {meta_path}: {e}");
    }
}

pub fn load_checkpoint(cfg: &RetaimNetConfig, path: &str, device: &Device) -> RetaimNet {
    cfg.init(device).load_file(path)
}

/// Pre-allocated host scratch buffers reused across every ping-pong rollout step (zero per-step heap allocs).
struct RolloutScratch {
    opp_indices: Vec<i32>,
    is_opp_host: Vec<f32>,
    gather_idx: Vec<i32>,
}

impl RolloutScratch {
    fn new(max_half: usize) -> Self {
        Self {
            opp_indices: Vec::with_capacity(max_half),
            is_opp_host: vec![0.0; max_half],
            gather_idx: vec![0; max_half],
        }
    }
}

/// Enqueue one rollout sub-batch asynchronously onto Metal/CUDA without calling `into_data()`.
/// Returns a lazy `[B, 3]` packed tensor (`action_f32, chosen_log_prob, value`) so CPU can step
/// the peer half in parallel before reading back!
#[allow(clippy::too_many_arguments)]
fn enqueue_rollout_half(
    infer_net: &RetaimNet,
    pfsp_opp_net: Option<&RetaimNet>,
    pfsp_limit_in_half: usize,
    out: &StepBatchOut,
    infer_device: &Device,
    scratch: &mut RolloutScratch,
) -> Tensor<2> {
    let b = out.next_actors.len();
    let obs_t =
        Tensor::<1>::from_data(out.actor_obs.as_slice(), infer_device).reshape([b, ACTOR_OBS_DIM]);
    let tok_t = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), infer_device)
        .reshape([b, NUM_ENTITY_TOKENS]);
    let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), infer_device)
        .reshape([b, PRIVILEGED_DIM]);
    let msk_t = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), infer_device)
        .reshape([b, ACTION_SPACE_SIZE]);

    // Rollout-only forward (skips unused belief_fc1/fc2; runs in FP16/BF16 on Metal/CUDA!)
    let (lp_t, val_t) =
        infer_net.forward_rollout(obs_t.clone(), tok_t.clone(), priv_t, msk_t.clone());
    let (mut act_f_t, mut chosen_lp_t) = sample_gumbel_on_device(lp_t, msk_t.clone(), infer_device);

    // Sparse PFSP opponent: alternate learner seat `i % 2` to avoid first-player win-rate bias;
    // run `opp_net` ONLY on envs in `0..pfsp_limit_in_half` where `actor != learner_seat`!
    if let Some(opp_net) = pfsp_opp_net
        && pfsp_limit_in_half > 0
    {
        let lim = pfsp_limit_in_half.min(b);
        scratch.opp_indices.clear();
        scratch.opp_indices.extend(
            out.next_actors[..lim]
                .iter()
                .enumerate()
                .filter_map(|(i, &a)| (a != (i % 2) as u8).then_some(i as i32)),
        );
        if !scratch.opp_indices.is_empty() {
            let idx_t = Tensor::<1, Int>::from_data(scratch.opp_indices.as_slice(), infer_device);
            let opp_obs = obs_t.select(0, idx_t.clone());
            let opp_tok = tok_t.select(0, idx_t.clone());
            let opp_msk = msk_t.select(0, idx_t.clone());
            let (olp, _) = opp_net.forward_policy(opp_obs, opp_tok, opp_msk.clone());
            let (opp_act_f, opp_lp_f) = sample_gumbel_on_device(olp, opp_msk, infer_device);

            // Scatter opponent actions & log-probs into `[b, 1]` via pre-allocated scratch buffers
            let is_opp = &mut scratch.is_opp_host[..b];
            let gather = &mut scratch.gather_idx[..b];
            is_opp.fill(0.0);
            gather.fill(0);
            for (slot_pos, &env_i) in scratch.opp_indices.iter().enumerate() {
                let ei = env_i as usize;
                is_opp[ei] = 1.0;
                gather[ei] = slot_pos as i32;
            }
            let use_opp = Tensor::<1>::from_data(&*is_opp, infer_device).reshape([b, 1]);
            let keep_self = use_opp.clone().neg().add_scalar(1.0f32);
            let g_idx = Tensor::<1, Int>::from_data(&*gather, infer_device);
            let opp_act_full = opp_act_f.select(0, g_idx.clone());
            let opp_lp_full = opp_lp_f.select(0, g_idx);

            act_f_t = act_f_t * keep_self.clone() + opp_act_full * use_opp.clone();
            chosen_lp_t = chosen_lp_t * keep_self + opp_lp_full * use_opp;
        }
    }

    Tensor::cat(vec![act_f_t, chosen_lp_t, val_t.unsqueeze_dim(1)], 1)
}

pub fn run_ppo_training(cfg: &PpoConfig, infer_device: &Device) {
    let deck_pool = resolve_deck_pool(cfg.decks_path.as_deref());
    let train_device = Device::autodiff(infer_device.clone());
    let net_cfg = RetaimNetConfig::new()
        .with_d_model(cfg.d_model)
        .with_n_heads(cfg.n_heads)
        .with_n_layers(cfg.n_layers);

    let mut model = match cfg.resume_path.as_deref() {
        Some(path) => {
            println!("[Retaim SOTA-v2 Burn-RL] Resuming weights from {path}");
            load_checkpoint(&net_cfg, path, &train_device)
        }
        None => net_cfg.init(&train_device),
    };
    let make_infer_net = |m: &RetaimNet| -> RetaimNet {
        let net = m.valid().to_device(infer_device);
        if cfg.infer_dtype != FloatDType::F32 {
            net.cast_float_dtype(cfg.infer_dtype)
        } else {
            net
        }
    };
    // Frozen DeepNash R-NaD reference policy on `infer_device` (no autodiff, optional FP16/BF16!)
    let mut reg_net_infer = make_infer_net(&model);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
        .init();

    let n = cfg.num_envs.max(1);
    let mut env = RustBatchEnv::with_decks(
        n,
        cfg.seed,
        cfg.hp_shaping,
        deck_pool.clone(),
        cfg.mix_random,
    );
    let h0 = if n >= 2 { n / 2 } else { n };
    let h1 = n - h0;
    let mut out0 = StepBatchOut::new(h0);
    let mut out1 = StepBatchOut::new(h1);
    env.reset_range_into(0..h0, &mut out0);
    if h1 > 0 {
        env.reset_range_into(h0..n, &mut out1);
    }
    let mut acts0 = vec![57usize; h0];
    let mut acts1 = vec![57usize; h1];
    let mut rng = MinStdRng::new(cfg.seed.wrapping_mul(997) + 17);

    let mut pool: VecDeque<PfspEntry> = VecDeque::with_capacity(cfg.pfsp_pool_size);
    let pfsp_envs = (n / 4).min(h0);

    let t_steps = cfg.rollout_steps.max(1);
    let batch_total = n * t_steps;
    let use_rnad = cfg.rnad_eta > 0.0;

    let mut obs_buf = vec![0.0f32; batch_total * ACTOR_OBS_DIM];
    let mut tok_buf = vec![0i32; batch_total * NUM_ENTITY_TOKENS];
    let mut priv_buf = vec![0.0f32; batch_total * PRIVILEGED_DIM];
    let mut mask_buf = vec![0.0f32; batch_total * ACTION_SPACE_SIZE];
    let mut act_buf = vec![0i32; batch_total];
    let mut logp_buf = vec![0.0f32; batch_total];
    let mut val_buf = vec![0.0f32; batch_total];
    let mut rew_buf = vec![0.0f32; batch_total];
    let mut done_buf = vec![false; batch_total];
    let mut actor_id_buf = vec![0u8; batch_total];
    // 1.0 for on-policy learner transitions, 0.0 for frozen PFSP opponent transitions (prevents off-policy PPO ratio corruption).
    let mut learner_mask_buf = vec![1.0f32; batch_total];

    let mut advantages = vec![0.0f32; batch_total];
    let mut returns = vec![0.0f32; batch_total];
    let mut last_gae = vec![0.0f32; n];
    let mut perm: Vec<i32> = (0..batch_total as i32).collect();
    let mut rollout_scratch = RolloutScratch::new(h0.max(h1));
    let mut next_vals = Vec::with_capacity(n);
    let mut next_actors = Vec::with_capacity(n);

    let start_time = Instant::now();
    let mut global_steps = 0usize;

    println!(
        "[Retaim SOTA-v2 Burn-RL] M4-PingPong R-NaD+PPO+PFSP | device={infer_device:?} | infer={:?} | envs={n} ({h0}+{h1}) | T={t_steps} | mb={} | d={} h={} L={} | rnad_eta={} | decks={} ({}) mix_random={:.2}",
        cfg.infer_dtype,
        cfg.minibatch_size,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.rnad_eta,
        deck_pool.source,
        deck_pool.len(),
        cfg.mix_random,
    );

    for update in 1..=cfg.total_updates {
        let should_log = cfg.log_every > 0 && (update == 1 || update % cfg.log_every == 0);

        // Cosine annealing LR schedule from `lr` down to `0.1 * lr`
        let progress = ((update - 1) as f64) / (cfg.total_updates.max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        let cur_lr = cfg.lr * (0.1 + 0.9 * cosine);

        if use_rnad
            && cfg.rnad_sync_every > 0
            && update > 1
            && (update - 1) % cfg.rnad_sync_every == 0
        {
            reg_net_infer = make_infer_net(&model);
        }

        let infer_net = make_infer_net(&model);
        let pfsp_idx = if pfsp_envs > 0 {
            select_pfsp_idx(&pool, &mut rng)
        } else {
            None
        };
        let pfsp_net_ref = pfsp_idx.map(|idx| &pool[idx].net);

        // ---- 1. Double-Buffered Async CPU<->GPU Ping-Pong Rollout ----
        let roll_t0 = Instant::now();
        let mut games_done = 0usize;
        let mut pfsp_self_wins = 0.0f32;
        let mut pfsp_games = 0.0f32;

        for t in 0..t_steps {
            let row0 = t * n;
            // Record half0 observations & enqueue half0 GPU forward asynchronously
            obs_buf[row0 * ACTOR_OBS_DIM..(row0 + h0) * ACTOR_OBS_DIM]
                .copy_from_slice(&out0.actor_obs);
            tok_buf[row0 * NUM_ENTITY_TOKENS..(row0 + h0) * NUM_ENTITY_TOKENS]
                .copy_from_slice(&out0.token_ids);
            priv_buf[row0 * PRIVILEGED_DIM..(row0 + h0) * PRIVILEGED_DIM]
                .copy_from_slice(&out0.critic_priv);
            mask_buf[row0 * ACTION_SPACE_SIZE..(row0 + h0) * ACTION_SPACE_SIZE]
                .copy_from_slice(&out0.action_mask_f32);
            actor_id_buf[row0..row0 + h0].copy_from_slice(&out0.next_actors);
            for i in 0..h0 {
                let is_pfsp_opp =
                    pfsp_net_ref.is_some() && i < pfsp_envs && out0.next_actors[i] != (i % 2) as u8;
                learner_mask_buf[row0 + i] = if is_pfsp_opp { 0.0 } else { 1.0 };
            }

            let packed0_t = enqueue_rollout_half(
                &infer_net,
                pfsp_net_ref,
                pfsp_envs,
                &out0,
                infer_device,
                &mut rollout_scratch,
            );

            // While M4 Metal GPU computes half0, step previous step's half1 on Rayon CPU cores!
            if h1 > 0 && t > 0 {
                let prev_row1 = (t - 1) * n + h0;
                env.step_range_into(h0..n, &acts1, &mut out1);
                rew_buf[prev_row1..prev_row1 + h1].copy_from_slice(&out1.rewards);
                done_buf[prev_row1..prev_row1 + h1].copy_from_slice(&out1.dones);
                games_done += out1.dones.iter().filter(|&&d| d).count();
            }

            // Read back half0's compact `[h0, 3]` results (overlapped with CPU work above!)
            let packed0_vec: Vec<f32> = packed0_t.into_data().try_to_vec().unwrap();
            for (i, slot) in acts0.iter_mut().enumerate() {
                let a = (packed0_vec[i * 3].round() as usize).min(ACTION_SPACE_SIZE - 1);
                *slot = a;
                act_buf[row0 + i] = a as i32;
                logp_buf[row0 + i] = packed0_vec[i * 3 + 1];
                val_buf[row0 + i] = packed0_vec[i * 3 + 2];
            }

            if h1 > 0 {
                let row1 = row0 + h0;
                // Record half1 observations & enqueue half1 GPU forward asynchronously
                obs_buf[row1 * ACTOR_OBS_DIM..(row1 + h1) * ACTOR_OBS_DIM]
                    .copy_from_slice(&out1.actor_obs);
                tok_buf[row1 * NUM_ENTITY_TOKENS..(row1 + h1) * NUM_ENTITY_TOKENS]
                    .copy_from_slice(&out1.token_ids);
                priv_buf[row1 * PRIVILEGED_DIM..(row1 + h1) * PRIVILEGED_DIM]
                    .copy_from_slice(&out1.critic_priv);
                mask_buf[row1 * ACTION_SPACE_SIZE..(row1 + h1) * ACTION_SPACE_SIZE]
                    .copy_from_slice(&out1.action_mask_f32);
                actor_id_buf[row1..row1 + h1].copy_from_slice(&out1.next_actors);
                learner_mask_buf[row1..row1 + h1].fill(1.0);

                let packed1_t = enqueue_rollout_half(
                    &infer_net,
                    None,
                    0,
                    &out1,
                    infer_device,
                    &mut rollout_scratch,
                );

                // While M4 Metal GPU computes half1, step half0 on Rayon CPU cores!
                env.step_range_into(0..h0, &acts0, &mut out0);
                rew_buf[row0..row0 + h0].copy_from_slice(&out0.rewards);
                done_buf[row0..row0 + h0].copy_from_slice(&out0.dones);
                for (i, (&done, &winner)) in out0.dones.iter().zip(out0.winners.iter()).enumerate()
                {
                    if done {
                        games_done += 1;
                        if i < pfsp_envs && pfsp_idx.is_some() {
                            pfsp_games += 1.0;
                            if winner == (i % 2) as u8 {
                                pfsp_self_wins += 1.0;
                            }
                        }
                    }
                }

                // Read back half1's compact `[h1, 3]` results
                let packed1_vec: Vec<f32> = packed1_t.into_data().try_to_vec().unwrap();
                for (i, slot) in acts1.iter_mut().enumerate() {
                    let a = (packed1_vec[i * 3].round() as usize).min(ACTION_SPACE_SIZE - 1);
                    *slot = a;
                    act_buf[row1 + i] = a as i32;
                    logp_buf[row1 + i] = packed1_vec[i * 3 + 1];
                    val_buf[row1 + i] = packed1_vec[i * 3 + 2];
                }
            } else {
                env.step_range_into(0..h0, &acts0, &mut out0);
                rew_buf[row0..row0 + h0].copy_from_slice(&out0.rewards);
                done_buf[row0..row0 + h0].copy_from_slice(&out0.dones);
                games_done += out0.dones.iter().filter(|&&d| d).count();
            }
        }
        // Finish the final step of half1 after the ping-pong loop
        if h1 > 0 && t_steps > 0 {
            let last_row1 = (t_steps - 1) * n + h0;
            env.step_range_into(h0..n, &acts1, &mut out1);
            rew_buf[last_row1..last_row1 + h1].copy_from_slice(&out1.rewards);
            done_buf[last_row1..last_row1 + h1].copy_from_slice(&out1.dones);
            games_done += out1.dones.iter().filter(|&&d| d).count();
        }
        if let Some(idx) = pfsp_idx
            && pfsp_games > 0.0
        {
            pool[idx].self_wins += pfsp_self_wins;
            pool[idx].games += pfsp_games;
        }
        global_steps += batch_total;
        let roll_ms = roll_t0.elapsed().as_secs_f64() * 1000.0;

        // ---- 2. Bootstrap final values + Zero-Sum Sign-Aware GAE ----
        let opt_t0 = Instant::now();
        next_vals.clear();
        next_actors.clear();
        {
            let eval_boot = |out: &StepBatchOut| -> Vec<f32> {
                let b = out.next_actors.len();
                let obs_t = Tensor::<1>::from_data(out.actor_obs.as_slice(), infer_device)
                    .reshape([b, ACTOR_OBS_DIM]);
                let tok_t = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), infer_device)
                    .reshape([b, NUM_ENTITY_TOKENS]);
                let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), infer_device)
                    .reshape([b, PRIVILEGED_DIM]);
                let v = infer_net.forward_value(obs_t, tok_t, priv_t);
                v.into_data().try_to_vec().unwrap()
            };
            next_vals.extend(eval_boot(&out0));
            next_actors.extend_from_slice(&out0.next_actors);
            if h1 > 0 {
                next_vals.extend(eval_boot(&out1));
                next_actors.extend_from_slice(&out1.next_actors);
            }
        }

        last_gae.fill(0.0);
        for t in (0..t_steps).rev() {
            let row = t * n;
            for (i, gae_slot) in last_gae.iter_mut().enumerate() {
                let non_term = if done_buf[row + i] { 0.0 } else { 1.0 };
                let (nv, na) = if t == t_steps - 1 {
                    (next_vals[i], next_actors[i])
                } else {
                    (val_buf[(t + 1) * n + i], actor_id_buf[(t + 1) * n + i])
                };
                let sign = if na == actor_id_buf[row + i] {
                    1.0
                } else {
                    -1.0
                };
                let delta = rew_buf[row + i] + cfg.gamma * non_term * sign * nv - val_buf[row + i];
                *gae_slot = delta + cfg.gamma * cfg.gae_lambda * non_term * sign * (*gae_slot);
                advantages[row + i] = *gae_slot;
                returns[row + i] = *gae_slot + val_buf[row + i];
            }
        }

        // Normalize advantages strictly over on-policy learner transitions
        let mut lm_sum = 0.0f32;
        let mut adv_sum = 0.0f32;
        for (&a, &lm) in advantages.iter().zip(learner_mask_buf.iter()) {
            adv_sum += a * lm;
            lm_sum += lm;
        }
        let lm_denom = lm_sum.max(1.0);
        let adv_mean = adv_sum / lm_denom;
        let mut adv_var_sum = 0.0f32;
        for (&a, &lm) in advantages.iter().zip(learner_mask_buf.iter()) {
            let d = a - adv_mean;
            adv_var_sum += d * d * lm;
        }
        let adv_std = (adv_var_sum / lm_denom + 1e-8).sqrt();
        for (a, &lm) in advantages.iter_mut().zip(learner_mask_buf.iter()) {
            *a = if lm > 0.5 {
                (*a - adv_mean) / adv_std
            } else {
                0.0
            };
        }

        // ---- 3. Upload Entire Rollout to Metal/CUDA ONCE + Precompute R-NaD ONCE (3x faster!) ----
        let all_obs = Tensor::<1>::from_data(obs_buf.as_slice(), &train_device)
            .reshape([batch_total, ACTOR_OBS_DIM]);
        let all_tok = Tensor::<1, Int>::from_data(tok_buf.as_slice(), &train_device)
            .reshape([batch_total, NUM_ENTITY_TOKENS]);
        let all_priv = Tensor::<1>::from_data(priv_buf.as_slice(), &train_device)
            .reshape([batch_total, PRIVILEGED_DIM]);
        let all_mask = Tensor::<1>::from_data(mask_buf.as_slice(), &train_device)
            .reshape([batch_total, ACTION_SPACE_SIZE]);
        let all_act = Tensor::<1, Int>::from_data(act_buf.as_slice(), &train_device)
            .reshape([batch_total, 1]);
        let all_old_lp = Tensor::<1>::from_data(logp_buf.as_slice(), &train_device);
        let all_old_val = Tensor::<1>::from_data(val_buf.as_slice(), &train_device);
        let all_adv = Tensor::<1>::from_data(advantages.as_slice(), &train_device);
        let all_ret = Tensor::<1>::from_data(returns.as_slice(), &train_device);
        let all_learner_mask = Tensor::<1>::from_data(learner_mask_buf.as_slice(), &train_device);

        // Precompute frozen R-NaD reference log-probs ONCE on `infer_device` (no autodiff, FP16 on Metal/CUDA!)
        // instead of re-evaluating `reg_net` across every PPO epoch (3x less R-NaD compute!).
        let all_reg_lp: Option<Tensor<2>> = if use_rnad {
            let chunk_sz = cfg.minibatch_size.max(256);
            let mut reg_chunks = Vec::with_capacity(batch_total.div_ceil(chunk_sz));
            let mut start = 0usize;
            while start < batch_total {
                let end = (start + chunk_sz).min(batch_total);
                let len = end - start;
                let o_i = Tensor::<1>::from_data(
                    &obs_buf[start * ACTOR_OBS_DIM..end * ACTOR_OBS_DIM],
                    infer_device,
                )
                .reshape([len, ACTOR_OBS_DIM]);
                let t_i = Tensor::<1, Int>::from_data(
                    &tok_buf[start * NUM_ENTITY_TOKENS..end * NUM_ENTITY_TOKENS],
                    infer_device,
                )
                .reshape([len, NUM_ENTITY_TOKENS]);
                let m_i = Tensor::<1>::from_data(
                    &mask_buf[start * ACTION_SPACE_SIZE..end * ACTION_SPACE_SIZE],
                    infer_device,
                )
                .reshape([len, ACTION_SPACE_SIZE]);
                let (lp_i, _) = reg_net_infer.forward_policy(o_i, t_i, m_i);
                reg_chunks.push(lp_i.to_device(&train_device));
                start = end;
            }
            Some(Tensor::cat(reg_chunks, 0))
        } else {
            None
        };

        let mut loss_acc_t: Option<Tensor<1>> = None;
        let mut mb_count = 0usize;

        let mb_size = cfg.minibatch_size.clamp(1, batch_total);
        for _ in 0..cfg.ppo_epochs {
            rng.shuffle(&mut perm);
            for chunk in perm.chunks(mb_size) {
                let idx_t = Tensor::<1, Int>::from_data(chunk, &train_device);

                let obs_t = all_obs.clone().select(0, idx_t.clone());
                let tok_t = all_tok.clone().select(0, idx_t.clone());
                let priv_t = all_priv.clone().select(0, idx_t.clone());
                let msk_t = all_mask.clone().select(0, idx_t.clone());
                let act_t = all_act.clone().select(0, idx_t.clone());
                let old_lp_t = all_old_lp.clone().select(0, idx_t.clone());
                let old_val_t = all_old_val.clone().select(0, idx_t.clone());
                let adv_t = all_adv.clone().select(0, idx_t.clone());
                let ret_t = all_ret.clone().select(0, idx_t.clone());
                let lm_t = all_learner_mask.clone().select(0, idx_t.clone());

                let (log_probs, values, belief_pred) =
                    model.forward_all(obs_t, tok_t, priv_t.clone(), msk_t.clone());

                let new_lp = log_probs.clone().gather(1, act_t).squeeze_dim::<1>(1);
                let ratio = ((new_lp - old_lp_t) * lm_t.clone()).exp();
                let surr1 = ratio.clone() * adv_t.clone();
                let surr2 = ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * adv_t;
                let lm_denom = lm_t.clone().sum().clamp_min(1.0);
                let pg_loss = -(surr1.min_pair(surr2) * lm_t).sum().div(lm_denom);

                let v_diff = values.clone() - ret_t.clone();
                let v_unclipped = v_diff.clone() * v_diff;
                let v_clipped_pred =
                    old_val_t.clone() + (values - old_val_t).clamp(-cfg.clip_coef, cfg.clip_coef);
                let vc_diff = v_clipped_pred - ret_t;
                let v_clipped = vc_diff.clone() * vc_diff;
                let v_loss = v_unclipped.max_pair(v_clipped).mean();

                let b_diff = belief_pred - priv_t;
                let belief_loss = (b_diff.clone() * b_diff).mean();

                // Mask illegal log-probs to 0.0 via `mask_fill` so `0.0 * (-inf)` can never yield NaN.
                let illegal_bool = msk_t.clone().lower_elem(0.5);
                let safe_lp = log_probs.mask_fill(illegal_bool.clone(), 0.0f32);
                let probs = safe_lp.clone().exp() * msk_t.clone();
                let entropy = -(probs.clone() * safe_lp.clone()).sum_dim(1).mean();

                let mut loss = pg_loss
                    + v_loss.mul_scalar(cfg.vf_coef)
                    + belief_loss.mul_scalar(cfg.belief_coef)
                    - entropy.mul_scalar(cfg.ent_coef);

                // Precomputed R-NaD KL(pi_theta || pi_reg) (zero extra forward pass inside epochs!)
                if let Some(ref reg_lp_all) = all_reg_lp {
                    let reg_lp_t = reg_lp_all
                        .clone()
                        .select(0, idx_t)
                        .mask_fill(illegal_bool, 0.0f32);
                    let kl_per_state = (probs * (safe_lp - reg_lp_t) * msk_t).sum_dim(1);
                    loss = loss + kl_per_state.mean().mul_scalar(cfg.rnad_eta);
                }

                if should_log {
                    let detached = loss.clone().detach();
                    loss_acc_t = Some(match loss_acc_t {
                        Some(acc) => acc + detached,
                        None => detached,
                    });
                    mb_count += 1;
                }

                let grads = loss.backward();
                let grads = GradientsParams::from_grads(grads, &model);
                model = optim.step(cur_lr, model, grads);
            }
        }
        let opt_ms = opt_t0.elapsed().as_secs_f64() * 1000.0;

        if cfg.pfsp_pool_size > 0
            && cfg.pfsp_snapshot_every > 0
            && update % cfg.pfsp_snapshot_every == 0
        {
            if pool.len() >= cfg.pfsp_pool_size {
                pool.pop_front();
            }
            pool.push_back(PfspEntry::new(make_infer_net(&model)));
        }

        if should_log {
            let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
            let sps = (global_steps as f64) / elapsed;
            // Single GPU -> CPU scalar readback per logged update (zero mid-update pipeline stalls!)
            let avg_loss = loss_acc_t
                .map(|t| t.into_scalar::<f32>() / (mb_count.max(1) as f32))
                .unwrap_or(0.0);
            println!(
                "upd={update:05} | steps={global_steps:9} | sps={sps:7.0} | roll={roll_ms:5.0}ms opt={opt_ms:5.0}ms | games={games_done:4} | pool={} | lr={cur_lr:.2e} | loss={avg_loss:.4}",
                pool.len()
            );
        }

        if cfg.eval_every > 0 && update % cfg.eval_every == 0 {
            let eval_net = model.valid().to_device(infer_device);
            let wr_rnd = evaluate_net_with_pool(&eval_net, infer_device, false, 32, 0, &deck_pool);
            let wr_srch = evaluate_net_with_pool(&eval_net, infer_device, true, 16, 2, &deck_pool);
            println!(
                "  >>> [Burn Eval @ upd={update}] vs Random: {:.1}% | vs Search(d=2): {:.1}%",
                wr_rnd * 100.0,
                wr_srch * 100.0
            );
        }

        if cfg.save_every > 0 && update % cfg.save_every == 0 {
            save_checkpoint_with_meta(
                &model.valid().to_device(infer_device),
                cfg,
                &deck_pool,
                update,
            );
        }
    }

    save_checkpoint_with_meta(
        &model.valid().to_device(infer_device),
        cfg,
        &deck_pool,
        cfg.total_updates,
    );
    println!(
        "[Retaim SOTA-v2 Burn-RL] Saved final checkpoint to {} (+ .meta.json)",
        cfg.save_path
    );
}
