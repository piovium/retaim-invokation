// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v5.0 Pure-Rust Self-Play Rao-Blackwellized R-NaD + PPO + Stratified Reservoir PFSP League
// trainer on Burn 0.22:
// - Rao-Blackwellized Exact Single-Counted R-NaD: state-level `k_t = D_KL(pi_old || pi_reg)` in
//   transformed self-play reward `r_tilde_t = r_t + F_t - eta * m_sp_t * k_t` (symmetric on
//   self-play, disabled on PFSP, zero action-sampling variance, zero double-counting).
// - Exact Potential-Based HP Shaping (`F_t = gamma*(1-d_t)*sigma_t*Phi(s_{t+1}) - Phi(s_t)`).
// - HL-Gauss 31-bin distributional `V_oracle` + `oracle_win_logit` + `p_win_logit` (50/50
//   distillation against `z_t` + `sg(sigmoid(oracle_win_logit))`) + 3 KataGo EOR aux heads.
// - Permutation-Invariant Belief Loss (`[0..8]` dice Huber + `[8..32]` bag Huber + `[32..64]` BCE).
// - FP32 EMA/SWA evaluation policy weights (`ema_decay = 0.995`).
// - Lightweight 1vN Exploiter slot (`exploiter_ratio = 0.20` selects lowest `ema_focus_wr` opp).
// - True Zero-Sync GPU Global L2 Grad Norm Clipping (`0.5`) via 2-pass `ModuleVisitor`.
// - Per-Env Stratified Reservoir PFSP (20 slots: 4 anchors + 12 reservoir + 4 recent; static-shape
//   single-opponent fast path).
// - Gated Double-Buffered CPU<->GPU Ping-Pong Rollout (`n >= 512 && cuda`) with
//   `infer_dtype` VRAM-halved observation storage.
// - Full `--resume` persistence (model + EMA + AdamW optimizer + `rnad_reg` + `.pfsp/` + `state.json`).
// - Held-out Generalization Eval (`meta` + `mutated-meta` + `unseen-synergy`) with paired-seat
//   duplicate matches.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, sigmoid, softmax};
use burn::tensor::{DType, Distribution, FloatDType, TensorData};
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, IDX_DECLARE_END};
use retaim_core::deck_pool::{
    DeckPool, OwnedDeckSpec, VERIFIED_CHAR_IDS, generate_synergy_deck, mutate_deck,
};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, VOCAB_SIZE,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::generated::vocab::VOCAB_HASH;

const UPSTREAM_TOML: &str = include_str!("../../../UPSTREAM.toml");
const PPO_TARGET_KL: f32 = 0.025;
const GLOBAL_GRAD_CLIP_NORM: f32 = 0.5;
const MAX_ACTIVE_PFSP_OPPS: usize = 1;
const PFSP_ANCHOR_SLOTS: usize = 4;
const PFSP_RESERVOIR_SLOTS: usize = 12;
const PFSP_RECENT_SLOTS: usize = 4;
const PFSP_ANCHOR_MILESTONES: [usize; 4] = [100_000_000, 300_000_000, 700_000_000, 1_500_000_000];
const HP_SHAPING_DECAY_STEPS: usize = 25_000_000;
const EMA_ADV_DECAY: f32 = 0.95;
const ADV_SCALE_MIN: f32 = 0.10;
const ADV_SCALE_MAX: f32 = 1.0;
const Z_LOSS_COEF: f32 = 1e-4;
const AUX_EOR_HP_COEF: f32 = 0.10;
const AUX_EOR_SURV_COEF: f32 = 0.05;
const AUX_EOR_KO_COEF: f32 = 0.05;
const ARCH_NAME: &str = "v5.0-compact-core32-ctx64";

use crate::model::{
    HL_NUM_BINS, HL_VMAX, HL_VMIN, RetaimNet, RetaimNetConfig, hl_gauss_targets_f32,
};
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
    /// Use ungated `ReLU²` FFN (`d_ff = 2 * d_model`) instead of SwiGLU.
    pub use_relu_sq: bool,
    /// Enable Burn `BalancedCheckpointing` gradient checkpointing on autodiff device.
    pub grad_checkpoint: bool,
    /// FP32 EMA/SWA decay for evaluation weights (`0.0` disables EMA).
    pub ema_decay: f32,
    /// Probability of selecting the lowest `ema_focus_wr` PFSP opponent in 1vN mode.
    pub exploiter_ratio: f32,
    pub pfsp_pool_size: usize,
    pub pfsp_snapshot_every: usize,
    pub log_every: usize,
    pub eval_every: usize,
    pub save_every: usize,
    pub save_path: String,
    /// Optional checkpoint path stem to resume training (model + optim + rnad_reg + state.json).
    pub resume_path: Option<String>,
    /// Deck pool source (`None` / `"v7.3"` -> latest embedded `decks/meta.toml`, `"classic"` -> 8 classic Meta decks, or TOML file path).
    pub decks_path: Option<String>,
    /// Optional asymmetric focus-deck pool (`"v7.3"`, `"classic"`, TOML path, or comma-separated 68-char share codes).
    pub focus_decks_path: Option<String>,
    /// Fraction `[0.0, 1.0]` of episodes that place a focus deck on a random seat against the general/opponent pool.
    pub focus_ratio: f32,
    /// Fraction `[0.0, 1.0]` of training episodes using Synergy-Aware General Decks from all 149 verified characters.
    pub mix_random: f32,
    /// Fraction `[0.0, 1.0]` of general/opponent deck samples legally mutated (4-8 card swaps) via `mutate_deck`.
    pub mutate_ratio: f32,
    /// Rollout & frozen R-NaD inference precision (`BF16` / `F16` / `F32`; optimizer weights remain FP32).
    pub infer_dtype: FloatDType,
    pub seed: u32,
}

pub fn default_infer_dtype() -> FloatDType {
    if cfg!(feature = "cuda") {
        FloatDType::BF16
    } else if cfg!(feature = "metal") {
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
            ppo_epochs: 2,
            lr: 3e-4,
            gamma: 0.999,
            gae_lambda: 0.95,
            clip_coef: 0.2,
            ent_coef: 0.015,
            vf_coef: 0.18,
            belief_coef: 0.25,
            rnad_eta: 0.02,
            rnad_sync_every: 50,
            hp_shaping: 0.015,
            d_model: 128,
            n_heads: 4,
            n_layers: 3,
            use_relu_sq: false,
            grad_checkpoint: false,
            ema_decay: 0.995,
            exploiter_ratio: 0.20,
            pfsp_pool_size: 20,
            pfsp_snapshot_every: 15,
            log_every: 5,
            eval_every: 20,
            save_every: 20,
            save_path: "checkpoints/burn_latest".to_string(),
            resume_path: None,
            decks_path: None,
            focus_decks_path: None,
            focus_ratio: 0.85,
            mix_random: 0.30,
            mutate_ratio: 0.0,
            infer_dtype: default_infer_dtype(),
            seed: 42,
        }
    }
}

impl PpoConfig {
    /// Apply hardware-tuned preset defaults (`m4`, `m4-pro`, `l4`, `cpu`).
    pub fn from_preset(preset: &str) -> Self {
        match preset {
            "m4" => Self {
                num_envs: 128,
                rollout_steps: 64,
                total_updates: 2000,
                minibatch_size: 1024,
                ppo_epochs: 2,
                d_model: 128,
                n_heads: 4,
                n_layers: 3,
                rnad_eta: 0.02,
                rnad_sync_every: 25,
                log_every: 10,
                eval_every: 100,
                save_every: 100,
                save_path: "checkpoints/m4_sota_v35".to_string(),
                ..Self::default()
            },
            "m4-pro" => Self {
                num_envs: 256,
                rollout_steps: 64,
                total_updates: 4000,
                minibatch_size: 2048,
                ppo_epochs: 2,
                d_model: 192,
                n_heads: 6,
                n_layers: 4,
                rnad_eta: 0.02,
                rnad_sync_every: 35,
                log_every: 10,
                eval_every: 100,
                save_every: 100,
                save_path: "checkpoints/m4_pro_sota_v35".to_string(),
                ..Self::default()
            },
            "l4" => Self {
                num_envs: 2048,
                rollout_steps: 128,
                total_updates: 2500,
                minibatch_size: 8192,
                ppo_epochs: 2,
                gamma: 0.999,
                d_model: 256,
                n_heads: 8,
                n_layers: 4,
                rnad_eta: 0.02,
                rnad_sync_every: 50,
                mutate_ratio: 0.15,
                log_every: 5,
                eval_every: 100,
                save_every: 100,
                save_path: "checkpoints/gcp_l4_sota_v50".to_string(),
                ..Self::default()
            },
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

// ============================================================================
// Stratified Reservoir PFSP League Pool (20 slots: 4 anchors + 12 reservoir + 4 recent)
// ============================================================================

struct PfspEntry {
    id: u64,
    global_steps: usize,
    net: RetaimNet,
    ema_wr: f32,
    ema_focus_wr: f32,
    ema_general_wr: f32,
    games: f32,
    focus_games: f32,
}

impl PfspEntry {
    fn new(id: u64, global_steps: usize, net: RetaimNet) -> Self {
        Self {
            id,
            global_steps,
            net,
            ema_wr: 0.5,
            ema_focus_wr: 0.5,
            ema_general_wr: 0.5,
            games: 0.0,
            focus_games: 0.0,
        }
    }

    #[inline]
    fn record_batch(
        &mut self,
        wins: f32,
        games: f32,
        focus_wins: f32,
        focus_games: f32,
        gen_wins: f32,
        gen_games: f32,
    ) {
        if games > 0.0 {
            let wr = (wins / games).clamp(0.0, 1.0);
            let w = 1.0 - 0.95f32.powf(games.min(40.0));
            self.ema_wr = (1.0 - w) * self.ema_wr + w * wr;
            self.games += games;
        }
        if focus_games > 0.0 {
            let wr = (focus_wins / focus_games).clamp(0.0, 1.0);
            let w = 1.0 - 0.95f32.powf(focus_games.min(40.0));
            self.ema_focus_wr = (1.0 - w) * self.ema_focus_wr + w * wr;
            self.focus_games += focus_games;
        }
        if gen_games > 0.0 {
            let wr = (gen_wins / gen_games).clamp(0.0, 1.0);
            let w = 1.0 - 0.95f32.powf(gen_games.min(40.0));
            self.ema_general_wr = (1.0 - w) * self.ema_general_wr + w * wr;
        }
    }

    #[inline]
    fn priority(&self) -> f32 {
        let diff = 1.0 - self.ema_wr.clamp(0.0, 1.0);
        diff * diff + 0.05
    }

    fn to_meta_json(&self, tier: &str) -> serde_json::Value {
        serde_json::json!({
            "tier": tier,
            "id": self.id,
            "global_steps": self.global_steps,
            "ema_wr": self.ema_wr,
            "ema_focus_wr": self.ema_focus_wr,
            "ema_general_wr": self.ema_general_wr,
            "games": self.games,
            "focus_games": self.focus_games,
        })
    }
}

#[derive(Clone, Debug)]
pub struct PfspPoolMeta {
    pub total_seen: usize,
    pub num_anchors: usize,
    pub num_reservoir: usize,
    pub num_recent: usize,
}

struct StratifiedPfspPool {
    max_total: usize,
    anchors: Vec<PfspEntry>,
    reservoir: Vec<PfspEntry>,
    recent: VecDeque<PfspEntry>,
    total_seen: usize,
    next_id: u64,
    next_anchor_milestone: usize,
}

impl StratifiedPfspPool {
    fn new(max_total: usize) -> Self {
        Self {
            max_total,
            anchors: Vec::with_capacity(PFSP_ANCHOR_SLOTS),
            reservoir: Vec::with_capacity(PFSP_RESERVOIR_SLOTS),
            recent: VecDeque::with_capacity(PFSP_RECENT_SLOTS),
            total_seen: 0,
            next_id: 1,
            next_anchor_milestone: 0,
        }
    }

    fn len(&self) -> usize {
        self.anchors.len() + self.reservoir.len() + self.recent.len()
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn meta(&self) -> PfspPoolMeta {
        PfspPoolMeta {
            total_seen: self.total_seen,
            num_anchors: self.anchors.len(),
            num_reservoir: self.reservoir.len(),
            num_recent: self.recent.len(),
        }
    }

    fn tier_win_rates(&self) -> (Option<f32>, Option<f32>, Option<f32>) {
        fn agg<'a>(it: impl Iterator<Item = &'a PfspEntry>) -> Option<f32> {
            let mut wr_sum = 0.0f32;
            let mut count = 0usize;
            for e in it {
                if e.games > 0.0 {
                    wr_sum += e.ema_wr;
                    count += 1;
                }
            }
            (count > 0).then_some(wr_sum / (count as f32))
        }
        (
            agg(self.anchors.iter()),
            agg(self.reservoir.iter()),
            agg(self.recent.iter()),
        )
    }

    fn get(&self, flat_idx: usize) -> &PfspEntry {
        let a = self.anchors.len();
        if flat_idx < a {
            return &self.anchors[flat_idx];
        }
        let r = self.reservoir.len();
        if flat_idx < a + r {
            return &self.reservoir[flat_idx - a];
        }
        &self.recent[flat_idx - a - r]
    }

    fn get_mut(&mut self, flat_idx: usize) -> &mut PfspEntry {
        let a = self.anchors.len();
        if flat_idx < a {
            return &mut self.anchors[flat_idx];
        }
        let r = self.reservoir.len();
        if flat_idx < a + r {
            return &mut self.reservoir[flat_idx - a];
        }
        &mut self.recent[flat_idx - a - r]
    }

    fn push_snapshot(
        &mut self,
        net: RetaimNet,
        global_steps: usize,
        total_target_steps: usize,
        rng: &mut MinStdRng,
    ) {
        if self.max_total == 0 {
            return;
        }
        self.total_seen += 1;
        let id = self.next_id;
        self.next_id += 1;
        let anchor_cap = PFSP_ANCHOR_SLOTS.min(self.max_total);
        let recent_cap = PFSP_RECENT_SLOTS.min(self.max_total.saturating_sub(anchor_cap).max(1));
        let reservoir_cap = self
            .max_total
            .saturating_sub(anchor_cap)
            .saturating_sub(recent_cap)
            .min(PFSP_RESERVOIR_SLOTS);

        // Permanent anchor milestones at absolute step counts (`100M, 300M, 700M, 1.5B`),
        // with a smoke-run fallback so short runs still exercise the anchor tier.
        let hit_milestone = self.next_anchor_milestone < PFSP_ANCHOR_MILESTONES.len()
            && global_steps >= PFSP_ANCHOR_MILESTONES[self.next_anchor_milestone];
        let smoke_fallback = self.anchors.is_empty()
            && self.total_seen == 1
            && total_target_steps < PFSP_ANCHOR_MILESTONES[0];
        if self.anchors.len() < anchor_cap
            && self.len() < self.max_total
            && (hit_milestone || smoke_fallback)
        {
            if hit_milestone {
                while self.next_anchor_milestone < PFSP_ANCHOR_MILESTONES.len()
                    && global_steps >= PFSP_ANCHOR_MILESTONES[self.next_anchor_milestone]
                {
                    self.next_anchor_milestone += 1;
                }
            }
            self.anchors.push(PfspEntry::new(id, global_steps, net));
            return;
        }

        // Push newest into `recent`; when `recent` overflows, demote oldest into Algorithm-R reservoir
        if self.recent.len() >= recent_cap
            && let Some(evicted) = self.recent.pop_front()
            && reservoir_cap > 0
        {
            if self.reservoir.len() < reservoir_cap {
                self.reservoir.push(evicted);
            } else {
                let slot = rng.next_bound(self.total_seen.max(1));
                if slot < reservoir_cap {
                    self.reservoir[slot] = evicted;
                }
            }
        }
        if self.len() < self.max_total || !self.recent.is_empty() {
            self.recent.push_back(PfspEntry::new(id, global_steps, net));
        }
    }

    fn save_to_dir(&self, stem: &str) -> serde_json::Value {
        let dir = Path::new(&format!("{stem}.pfsp")).to_path_buf();
        if self.is_empty() && !dir.exists() {
            return serde_json::json!({
                "total_seen": self.total_seen,
                "next_id": self.next_id,
                "next_anchor_milestone": self.next_anchor_milestone,
                "entries": [],
            });
        }
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("[warn] failed to create PFSP dir {}: {e}", dir.display());
        }
        let mut keep_files = std::collections::HashSet::new();
        let mut entries_json = Vec::with_capacity(self.len());
        let mut save_entry = |tier: &str, e: &PfspEntry| {
            let fname = format!("{}.bpk", e.id);
            let fpath = dir.join(&fname);
            keep_files.insert(fname);
            if !fpath.exists()
                && let Some(pstr) = fpath.to_str()
            {
                save_checkpoint(&e.net, pstr);
            }
            entries_json.push(e.to_meta_json(tier));
        };
        for e in &self.anchors {
            save_entry("anchor", e);
        }
        for e in &self.reservoir {
            save_entry("reservoir", e);
        }
        for e in &self.recent {
            save_entry("recent", e);
        }
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                if let Some(name) = ent.file_name().to_str()
                    && name.ends_with(".bpk")
                    && !keep_files.contains(name)
                {
                    let _ = std::fs::remove_file(ent.path());
                }
            }
        }
        serde_json::json!({
            "total_seen": self.total_seen,
            "next_id": self.next_id,
            "next_anchor_milestone": self.next_anchor_milestone,
            "entries": entries_json,
        })
    }

    fn load_from_state(
        &mut self,
        stem: &str,
        pfsp_state: &serde_json::Value,
        net_cfg: &RetaimNetConfig,
        infer_device: &Device,
        infer_dtype: FloatDType,
    ) -> usize {
        if self.max_total == 0 {
            return 0;
        }
        let dir = Path::new(&format!("{stem}.pfsp")).to_path_buf();
        if let Some(ts) = pfsp_state["total_seen"].as_u64() {
            self.total_seen = ts as usize;
        }
        if let Some(nid) = pfsp_state["next_id"].as_u64() {
            self.next_id = nid.max(1);
        }
        if let Some(nam) = pfsp_state["next_anchor_milestone"].as_u64() {
            self.next_anchor_milestone = nam as usize;
        }
        let Some(entries) = pfsp_state["entries"].as_array() else {
            return 0;
        };
        let mut loaded = 0usize;
        let mut max_id = 0u64;
        for item in entries {
            let Some(id) = item["id"].as_u64() else {
                continue;
            };
            max_id = max_id.max(id);
            let fpath = dir.join(format!("{id}.bpk"));
            if !fpath.exists() {
                continue;
            }
            let Some(pstr) = fpath.to_str() else {
                continue;
            };
            let raw_net = load_checkpoint(net_cfg, pstr, infer_device);
            let net = if infer_dtype != FloatDType::F32 {
                raw_net.cast_float_dtype(infer_dtype)
            } else {
                raw_net
            };
            let entry = PfspEntry {
                id,
                global_steps: item["global_steps"].as_u64().unwrap_or(0) as usize,
                net,
                ema_wr: item["ema_wr"].as_f64().unwrap_or(0.5) as f32,
                ema_focus_wr: item["ema_focus_wr"].as_f64().unwrap_or(0.5) as f32,
                ema_general_wr: item["ema_general_wr"].as_f64().unwrap_or(0.5) as f32,
                games: item["games"].as_f64().unwrap_or(0.0) as f32,
                focus_games: item["focus_games"].as_f64().unwrap_or(0.0) as f32,
            };
            match item["tier"].as_str().unwrap_or("recent") {
                "anchor" => self.anchors.push(entry),
                "reservoir" => self.reservoir.push(entry),
                _ => self.recent.push_back(entry),
            }
            loaded += 1;
        }
        if self.next_id <= max_id {
            self.next_id = max_id + 1;
        }
        loaded
    }

    /// Select the pool entry with the lowest `ema_focus_wr` (among entries with `focus_games > 0`).
    fn pick_hardest_focus_opponent(&self) -> Option<usize> {
        let total = self.len();
        let mut best: Option<(usize, f32)> = None;
        for i in 0..total {
            let e = self.get(i);
            if e.focus_games > 0.0 && best.is_none_or(|(_, wr)| e.ema_focus_wr < wr) {
                best = Some((i, e.ema_focus_wr));
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Sample up to `max_k` distinct opponent flat indices weighted by PFSP priority `(1 - wr)^2 + 0.05`.
    fn sample_active_opponents(&self, max_k: usize, rng: &mut MinStdRng) -> Vec<usize> {
        let total = self.len();
        if total == 0 || max_k == 0 {
            return Vec::new();
        }
        let k = total.min(max_k);
        let mut weights: Vec<f32> = (0..total).map(|i| self.get(i).priority()).collect();
        let mut picked = Vec::with_capacity(k);
        for _ in 0..k {
            let sum: f32 = weights.iter().sum();
            if sum <= 1e-8 {
                break;
            }
            let u = (rng.next_u32() as f32 / 2_147_483_647.0) * sum;
            let mut acc = 0.0f32;
            let mut choice = total - 1;
            for (idx, &w) in weights.iter().enumerate() {
                if w <= 0.0 {
                    continue;
                }
                acc += w;
                if acc >= u {
                    choice = idx;
                    break;
                }
            }
            weights[choice] = 0.0;
            picked.push(choice);
        }
        picked
    }
}

// ============================================================================
// True Zero-Sync GPU Global L2 Gradient Norm Clipping (2-pass ModuleVisitor)
// ============================================================================

fn sync_first_grad(model: &RetaimNet, grads: &GradientsParams) {
    struct FirstGrad<'a> {
        grads: &'a GradientsParams,
        done: bool,
    }
    impl ModuleVisitor for FirstGrad<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !self.done
                && let Some(g) = self.grads.get::<D>(param.id)
            {
                let n = g.shape().num_elements().max(1);
                let _ = g
                    .reshape([n])
                    .slice(0..1)
                    .cast(FloatDType::F32)
                    .into_scalar::<f32>();
                self.done = true;
            }
        }
    }
    let mut v = FirstGrad { grads, done: false };
    model.visit(&mut v);
}

fn sync_first_param(model: &RetaimNet) {
    struct FirstParam {
        done: bool,
    }
    impl ModuleVisitor for FirstParam {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !self.done {
                let t = param.val();
                let n = t.shape().num_elements().max(1);
                let _ = t
                    .reshape([n])
                    .slice(0..1)
                    .cast(FloatDType::F32)
                    .into_scalar::<f32>();
                self.done = true;
            }
        }
    }
    let mut v = FirstParam { done: false };
    model.visit(&mut v);
}

/// Clip gradients by global L2 norm `max_norm` (and optional `inv_loss_scale` for AMP)
/// entirely on-device with ZERO `.into_scalar()` syncs, returning the pre-clip unscaled norm `[1]`.
pub fn clip_global_grad_norm_unscaled(
    model: &RetaimNet,
    grads: &mut GradientsParams,
    max_norm: f32,
    inv_loss_scale: f32,
) -> Option<Tensor<1>> {
    struct NormSqVisitor<'a> {
        grads: &'a GradientsParams,
        total_sq: Option<Tensor<1>>,
    }
    impl ModuleVisitor for NormSqVisitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(g) = self.grads.get::<D>(param.id) {
                let g_f32 = if g.dtype() != DType::F32 {
                    g.cast(FloatDType::F32)
                } else {
                    g
                };
                let sq = g_f32.clone().mul(g_f32).sum();
                self.total_sq = Some(match self.total_sq.take() {
                    Some(acc) => acc + sq,
                    None => sq,
                });
            }
        }
    }

    let mut pass1 = NormSqVisitor {
        grads,
        total_sq: None,
    };
    model.visit(&mut pass1);
    let total_sq = pass1.total_sq?;

    let pre_clip_norm = total_sq.add_scalar(1e-12f32).sqrt();
    let unscaled_norm = pre_clip_norm.clone().mul_scalar(inv_loss_scale).detach();

    // Pure on-device scale factor `[1]`: min(inv_loss_scale, max_norm / sqrt(total_sq + 1e-12))
    let scale = pre_clip_norm
        .recip()
        .mul_scalar(max_norm)
        .clamp_max(inv_loss_scale);

    struct ScaleVisitor<'a> {
        grads: &'a mut GradientsParams,
        scale: Tensor<1>,
    }
    impl ModuleVisitor for ScaleVisitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(g) = self.grads.remove::<D>(param.id) {
                let g_dtype = g.dtype();
                let s = if self.scale.dtype() != g_dtype {
                    let fd = match g_dtype {
                        DType::F16 => FloatDType::F16,
                        DType::BF16 => FloatDType::BF16,
                        _ => FloatDType::F32,
                    };
                    self.scale.clone().cast(fd)
                } else {
                    self.scale.clone()
                };
                let scaled = g.mul(s.reshape([1usize; D]));
                self.grads.register(param.id, scaled);
            }
        }
    }

    let mut pass2 = ScaleVisitor { grads, scale };
    model.visit(&mut pass2);
    Some(unscaled_norm)
}

/// Clip gradients by global L2 norm `max_norm` entirely on-device with ZERO `.into_scalar()` syncs!
#[cfg_attr(not(test), allow(dead_code))]
pub fn clip_global_grad_norm(model: &RetaimNet, grads: &mut GradientsParams, max_norm: f32) {
    let _ = clip_global_grad_norm_unscaled(model, grads, max_norm, 1.0);
}

// ============================================================================
// Loss Helpers (Huber & Numerically Stable BCE-with-Logits)
// ============================================================================

#[inline]
fn huber_elementwise<const D: usize>(diff: Tensor<D>, delta: f32) -> Tensor<D> {
    let abs_d = diff.abs();
    let quad = abs_d.clone().clamp_max(delta);
    let lin = abs_d - quad.clone();
    quad.clone() * quad * 0.5 + lin.mul_scalar(delta)
}

#[inline]
fn bce_with_logits_elementwise(logits: Tensor<2>, targets: Tensor<2>) -> Tensor<2> {
    // Numerically stable: max(x, 0) - x * y + ln(1 + exp(-|x|))
    let pos = logits.clone().clamp_min(0.0f32);
    let neg_abs = logits.clone().abs().neg();
    pos - logits * targets + neg_abs.exp().add_scalar(1.0f32).log()
}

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
    let act_idx = (log_probs.clone() + gumbel + penalty).argmax(1);
    let chosen_lp = log_probs.gather(1, act_idx.clone());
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
    best_i.or(first_legal).unwrap_or(IDX_DECLARE_END)
}

pub fn resolve_deck_pool(spec: Option<&str>) -> DeckPool {
    match spec {
        None | Some("v7.3") | Some("latest") => DeckPool::builtin_v73(),
        Some("classic") => DeckPool::classic_meta(),
        Some(path) => DeckPool::from_file(&REGISTRY_V2, Path::new(path))
            .unwrap_or_else(|e| panic!("failed to load --decks {path}: {e}")),
    }
}

/// Resolve an asymmetric focus-deck pool from `"v7.3"` / `"meta"` / `"classic"`, a TOML path,
/// or comma-separated 68-char GI TCG share code(s).
pub fn resolve_focus_deck_pool(spec: &str) -> DeckPool {
    let trimmed = spec.trim();
    if matches!(trimmed, "v7.3" | "latest" | "meta" | "classic")
        || trimmed.ends_with(".toml")
        || Path::new(trimmed).exists()
    {
        return resolve_deck_pool(Some(if trimmed == "meta" { "v7.3" } else { trimmed }));
    }
    let mut decks = Vec::new();
    for (idx, raw_code) in trimmed.split(',').enumerate() {
        let code = raw_code.trim();
        if code.is_empty() {
            continue;
        }
        let (chars, cards) = retaim_core::share_code::decode_share_code(&REGISTRY_V2, code)
            .unwrap_or_else(|e| panic!("invalid --focus-decks share code #{idx}: {e}"));
        let spec = OwnedDeckSpec {
            name: format!("focus_{idx}"),
            characters: chars,
            cards,
            weight: 1.0,
            tags: vec!["focus".to_string()],
        };
        retaim_core::deck_pool::verify_deck(&REGISTRY_V2, &spec)
            .unwrap_or_else(|e| panic!("illegal --focus-decks share code #{idx}: {e}"));
        decks.push(spec);
    }
    DeckPool::from_owned("cli:focus_codes", decks)
        .unwrap_or_else(|e| panic!("failed to build --focus-decks pool: {e}"))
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

/// Build a deterministic mutated-meta deck pool (swapping 4-8 cards legally per deck).
pub fn build_mutated_meta_pool(base_pool: &DeckPool, seed: u32) -> DeckPool {
    let mut rng = MinStdRng::new(seed.max(1));
    let decks: Vec<OwnedDeckSpec> = base_pool
        .decks
        .iter()
        .map(|d| mutate_deck(&REGISTRY_V2, d, &mut rng))
        .collect();
    DeckPool::from_owned(format!("{}-mutated", base_pool.source), decks)
        .expect("mutated meta decks must form a valid pool")
}

/// Build a deterministic held-out unseen-synergy deck pool from all 149 verified characters.
pub fn build_unseen_synergy_pool(count: usize, seed: u32) -> DeckPool {
    let mut rng = MinStdRng::new(seed.max(1));
    let decks: Vec<OwnedDeckSpec> = (0..count.max(2))
        .map(|_| generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, &mut rng))
        .collect();
    DeckPool::from_owned("unseen-synergy".to_string(), decks)
        .expect("generated synergy decks must form a valid pool")
}

/// Evaluate an inference `RetaimNet` on a specific `DeckPool` using paired-seat duplicate matches
/// (games `2*k` and `2*k+1` play identical matchups & RNG seeds from opposite seats),
/// compacting GPU batches strictly to active model-turn games.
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
    let mut env = RustBatchEnv::paired_eval(
        num_games,
        if vs_search { 99991 } else { 77773 },
        deck_pool.clone(),
    );
    evaluate_net_with_env(
        net,
        infer_device,
        vs_search,
        num_games,
        search_depth,
        &mut env,
    )
}

/// Evaluate an inference `RetaimNet` piloting `focus_pool` at seat `i % 2` against `opp_pool`
/// using mirror-duplicate seeds across pairs.
pub fn evaluate_focus_vs_pool(
    net: &RetaimNet,
    infer_device: &Device,
    vs_search: bool,
    num_games: usize,
    search_depth: u8,
    focus_pool: &DeckPool,
    opp_pool: &DeckPool,
) -> f32 {
    if num_games == 0 {
        return 0.0;
    }
    let mut env = RustBatchEnv::paired_focus_eval(
        num_games,
        if vs_search { 99991 } else { 77773 },
        focus_pool,
        opp_pool,
    );
    evaluate_net_with_env(
        net,
        infer_device,
        vs_search,
        num_games,
        search_depth,
        &mut env,
    )
}

fn evaluate_net_with_env(
    net: &RetaimNet,
    infer_device: &Device,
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
    let mut compact_msk = Vec::with_capacity(num_games * ACTION_SPACE_SIZE);
    let mut chosen = vec![IDX_DECLARE_END; num_games];
    let mut wins = 0usize;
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
                compact_msk.extend_from_slice(
                    &step_out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE],
                );
            }
            let obs_t = Tensor::<1>::from_data(compact_obs.as_slice(), infer_device)
                .reshape([mb, ACTOR_OBS_DIM]);
            let tok_t = Tensor::<1, Int>::from_data(compact_tok.as_slice(), infer_device)
                .reshape([mb, NUM_ENTITY_TOKENS]);
            let eq_t = Tensor::<1, Int>::from_data(compact_eq.as_slice(), infer_device)
                .reshape([mb, CHAR_EQUIP_SLOTS]);
            let msk_t = Tensor::<1>::from_data(compact_msk.as_slice(), infer_device)
                .reshape([mb, ACTION_SPACE_SIZE]);
            let (lp_t, _) = net.forward_policy(obs_t, tok_t, eq_t, msk_t);
            lp_t.into_data().try_to_vec().unwrap()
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
                let lrow =
                    &lp_vec[model_pos * ACTION_SPACE_SIZE..(model_pos + 1) * ACTION_SPACE_SIZE];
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
                if step_out.winners[i] == (i % 2) as u8 {
                    wins += 1;
                }
            }
        }
    }

    (wins as f32) / (num_games as f32)
}

/// Run the 3-split held-out generalization eval (`meta`, `mutated-meta`, `unseen-synergy`)
/// using paired-seat duplicate matches.
pub fn evaluate_generalization_suite(
    net: &RetaimNet,
    infer_device: &Device,
    deck_pool: &DeckPool,
    games_per_split: usize,
    vs_search: bool,
    search_depth: u8,
) -> GeneralizationReport {
    let games = games_per_split.max(2) & !1; // even for paired-seat duplicates
    let mutated_pool = build_mutated_meta_pool(deck_pool, 314_159);
    let unseen_pool = build_unseen_synergy_pool(16, 271_828);
    GeneralizationReport {
        meta_wr: evaluate_net_with_pool(
            net,
            infer_device,
            vs_search,
            games,
            search_depth,
            deck_pool,
        ),
        mutated_meta_wr: evaluate_net_with_pool(
            net,
            infer_device,
            vs_search,
            games,
            search_depth,
            &mutated_pool,
        ),
        unseen_synergy_wr: evaluate_net_with_pool(
            net,
            infer_device,
            vs_search,
            games,
            search_depth,
            &unseen_pool,
        ),
    }
}

// ============================================================================
// Full `--resume` Checkpoint Persistence (Model + Optim + R-NaD Reg + state.json)
// ============================================================================

fn ckpt_stem(path: &str) -> &str {
    path.strip_suffix(".bpk")
        .or_else(|| path.strip_suffix(".mpk"))
        .unwrap_or(path)
}

fn atomic_write_bytes(path: &str, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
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

#[allow(clippy::too_many_arguments)]
fn save_full_training_checkpoint(
    model_infer: &RetaimNet,
    ema_infer: Option<&RetaimNet>,
    reg_net_infer: &RetaimNet,
    optim: &burn::optim::ModuleOptimizer,
    cfg: &PpoConfig,
    pool: &DeckPool,
    pfsp_pool: &StratifiedPfspPool,
    updates_done: usize,
    global_steps: usize,
    ema_adv_std: f32,
) {
    save_checkpoint(model_infer, &cfg.save_path);
    let stem = ckpt_stem(&cfg.save_path);
    if let Some(ema_net) = ema_infer {
        let ema_path = format!("{stem}.ema.bpk");
        save_checkpoint(ema_net, &ema_path);
    }
    let pfsp_meta = pfsp_pool.meta();

    // Save AdamW optimizer moments atomically (`<stem>.optim.mpk`)
    let optim_tmp = format!("{stem}.optim.tmp.mpk");
    let optim_path = format!("{stem}.optim.mpk");
    if let Err(e) = optim.save(&optim_tmp) {
        eprintln!("[warn] failed to save optimizer state {optim_tmp}: {e}");
    } else if let Err(e) = std::fs::rename(&optim_tmp, &optim_path) {
        eprintln!("[warn] failed to rename optimizer state {optim_tmp} -> {optim_path}: {e}");
    }

    // Save R-NaD reference policy (`<stem>.rnad.mpk`)
    let rnad_path = format!("{stem}.rnad.mpk");
    save_checkpoint(reg_net_infer, &rnad_path);

    // Save PFSP league snapshots (`<stem>.pfsp/<id>.bpk`)
    let pfsp_state = pfsp_pool.save_to_dir(stem);

    let vocab_hash_hex = format!("{VOCAB_HASH:#018x}");

    // Save full resume state (`<stem>.state.json`)
    let state_json = serde_json::json!({
        "arch": ARCH_NAME,
        "vocab_hash": vocab_hash_hex,
        "update": updates_done,
        "global_steps": global_steps,
        "ema_adv_std": ema_adv_std,
        "pfsp_meta": {
            "total_seen": pfsp_meta.total_seen,
            "num_anchors": pfsp_meta.num_anchors,
            "num_reservoir": pfsp_meta.num_reservoir,
            "num_recent": pfsp_meta.num_recent,
        },
        "pfsp_pool": pfsp_state,
        "arch_cfg": {
            "vocab_size": VOCAB_SIZE,
            "vocab_hash": vocab_hash_hex,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "use_relu_sq": cfg.use_relu_sq,
        },
    });
    let state_path = format!("{stem}.state.json");
    if let Ok(pretty) = serde_json::to_string_pretty(&state_json)
        && let Err(e) = atomic_write_bytes(&state_path, pretty.as_bytes())
    {
        eprintln!("[warn] failed to write training state {state_path}: {e}");
    }

    // Maintain `.meta.json` summary alongside checkpoint
    let meta = serde_json::json!({
        "arch": ARCH_NAME,
        "vocab_hash": vocab_hash_hex,
        "upstream_commit": parse_upstream_field("commit"),
        "gi_version": parse_upstream_field("game_version"),
        "decks_source": pool.source,
        "num_decks": pool.len(),
        "focus_decks": cfg.focus_decks_path,
        "focus_ratio": if cfg.focus_decks_path.is_some() { cfg.focus_ratio } else { 0.0 },
        "mix_random": cfg.mix_random,
        "mutate_ratio": cfg.mutate_ratio,
        "updates": updates_done,
        "global_steps": global_steps,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "use_relu_sq": cfg.use_relu_sq,
        "ema_decay": cfg.ema_decay,
        "exploiter_ratio": cfg.exploiter_ratio,
        "rnad_eta": cfg.rnad_eta,
    });
    let meta_path = format!("{stem}.meta.json");
    if let Ok(pretty) = serde_json::to_string_pretty(&meta)
        && let Err(e) = atomic_write_bytes(&meta_path, pretty.as_bytes())
    {
        eprintln!("[warn] failed to write checkpoint metadata {meta_path}: {e}");
    }
}

/// Load saved architecture hyperparameters `(d_model, n_heads, n_layers, use_relu_sq)` from
/// `<stem>.state.json` or `<stem>.meta.json` (also stripping a trailing `.ema` stem if given).
/// Logs a warning if the saved `vocab_hash` differs from the compiled `VOCAB_HASH`.
pub fn load_meta_arch_cfg(ckpt_path: &str) -> Option<(usize, usize, usize, bool)> {
    let raw_stem = ckpt_stem(ckpt_path);
    let stem = raw_stem.strip_suffix(".ema").unwrap_or(raw_stem);
    let expected_hash = format!("{VOCAB_HASH:#018x}");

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
            return Some((d as usize, h as usize, l as usize, use_relu_sq));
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
        return Some((d as usize, h as usize, l as usize, use_relu_sq));
    }
    None
}

pub fn load_checkpoint(cfg: &RetaimNetConfig, path: &str, device: &Device) -> RetaimNet {
    cfg.init(device).load_file(path)
}

/// Load a checkpoint for live inference (`eval` / `bot`), casting to `F16` on GPU backends
/// and defensively keeping `F32` on `flex`/`amx` (preventing scalar `f16` loops if an `F16`
/// checkpoint such as `.rnad.mpk` is ever passed).
pub fn load_checkpoint_for_inference(
    cfg: &RetaimNetConfig,
    path: &str,
    device: &Device,
) -> RetaimNet {
    let net = load_checkpoint(cfg, path, device);
    #[cfg(any(feature = "metal", feature = "cuda", feature = "wgpu"))]
    {
        net.cast_float_dtype(FloatDType::F16)
    }
    #[cfg(not(any(feature = "metal", feature = "cuda", feature = "wgpu")))]
    {
        net.cast_float_dtype(FloatDType::F32)
    }
}

// ============================================================================
// Rollout Inference Helper (supports up to 4 active Stratified PFSP opponents)
// ============================================================================

struct RolloutScratch {
    opp_indices: Vec<i32>,
    is_opp_host: Vec<f32>,
    gather_idx: Vec<i32>,
}

impl RolloutScratch {
    fn new(max_n: usize) -> Self {
        Self {
            opp_indices: Vec::with_capacity(max_n),
            is_opp_host: vec![0.0; max_n],
            gather_idx: vec![0; max_n],
        }
    }
}

struct ChunkInferResult {
    obs_t: Tensor<2>,
    tok_t: Tensor<2, Int>,
    eq_t: Tensor<2, Int>,
    priv_t: Tensor<2>,
    mask_t: Tensor<2>,
    old_lp_t: Option<Tensor<2>>,
    packed_vec: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn infer_rollout_chunk(
    step_out: &StepBatchOut,
    env_offset: usize,
    chunk_n: usize,
    pfsp_envs: usize,
    active_opps: &[usize],
    pool: &StratifiedPfspPool,
    infer_net: &RetaimNet,
    infer_device: &Device,
    infer_dtype: FloatDType,
    keep_old_lp: bool,
    scratch: &mut RolloutScratch,
) -> ChunkInferResult {
    let obs_t = if infer_dtype == FloatDType::BF16 && step_out.has_bf16() {
        Tensor::<2>::from_data(
            TensorData::from_bytes_vec(
                step_out.actor_obs_bf16.clone(),
                [chunk_n, ACTOR_OBS_DIM],
                DType::BF16,
            ),
            (infer_device, DType::BF16),
        )
    } else {
        let t = Tensor::<1>::from_data(step_out.actor_obs.as_slice(), infer_device)
            .reshape([chunk_n, ACTOR_OBS_DIM]);
        if infer_dtype != FloatDType::F32 {
            t.cast(infer_dtype)
        } else {
            t
        }
    };
    let tok_t = Tensor::<1, Int>::from_data(step_out.token_ids.as_slice(), infer_device)
        .reshape([chunk_n, NUM_ENTITY_TOKENS]);
    let eq_t = Tensor::<1, Int>::from_data(step_out.char_equip_ids.as_slice(), infer_device)
        .reshape([chunk_n, CHAR_EQUIP_SLOTS]);
    let priv_t = if infer_dtype == FloatDType::BF16 && step_out.has_bf16() {
        Tensor::<2>::from_data(
            TensorData::from_bytes_vec(
                step_out.critic_priv_bf16.clone(),
                [chunk_n, PRIVILEGED_DIM],
                DType::BF16,
            ),
            (infer_device, DType::BF16),
        )
    } else {
        let t = Tensor::<1>::from_data(step_out.critic_priv.as_slice(), infer_device)
            .reshape([chunk_n, PRIVILEGED_DIM]);
        if infer_dtype != FloatDType::F32 {
            t.cast(infer_dtype)
        } else {
            t
        }
    };
    let msk_t = Tensor::<1>::from_data(step_out.action_mask_f32.as_slice(), infer_device)
        .reshape([chunk_n, ACTION_SPACE_SIZE]);

    let (lp_t, val_t, pwin_t) = infer_net.forward_rollout(
        obs_t.clone(),
        tok_t.clone(),
        eq_t.clone(),
        priv_t.clone(),
        msk_t.clone(),
    );
    let old_lp_t = keep_old_lp.then(|| {
        let illegal_b = msk_t.clone().lower_elem(0.5);
        let masked = lp_t.clone().mask_fill(illegal_b, 0.0f32);
        if infer_dtype != FloatDType::F32 {
            masked.cast(infer_dtype)
        } else {
            masked
        }
    });
    let (mut act_f_t, mut chosen_lp_t) = sample_gumbel_on_device(lp_t, msk_t.clone(), infer_device);

    // Per-env Stratified Reservoir PFSP:
    // - On single-opponent fast path (`active_opps.len() == 1`), run one constant-shape
    //   `[0..local_lim]` forward with zero H2D uploads or scatter/gather kernels, and merge
    //   opponent-turn rows on CPU after a single combined D2H readback.
    // - Packed stride is 4 floats per env: `[act_f, chosen_lp, v_oracle, p_win]`.
    let packed_vec: Vec<f32> = if active_opps.len() == 1 && pfsp_envs > env_offset {
        let local_lim = (pfsp_envs - env_offset).min(chunk_n);
        let any_opp_turn = step_out
            .next_actors
            .iter()
            .enumerate()
            .take(local_lim)
            .any(|(local_i, &next_actor)| next_actor != ((env_offset + local_i) % 2) as u8);
        if any_opp_turn {
            let opp_net = &pool.get(active_opps[0]).net;
            let opp_obs = obs_t.clone().slice([0..local_lim, 0..ACTOR_OBS_DIM]);
            let opp_tok = tok_t.clone().slice([0..local_lim, 0..NUM_ENTITY_TOKENS]);
            let opp_eq = eq_t.clone().slice([0..local_lim, 0..CHAR_EQUIP_SLOTS]);
            let opp_msk = msk_t.clone().slice([0..local_lim, 0..ACTION_SPACE_SIZE]);
            let (olp, _) = opp_net.forward_policy(opp_obs, opp_tok, opp_eq, opp_msk.clone());
            let (opp_act_f, opp_lp_f) = sample_gumbel_on_device(olp, opp_msk, infer_device);

            let self_flat = Tensor::cat(
                vec![
                    act_f_t,
                    chosen_lp_t,
                    val_t.unsqueeze_dim(1),
                    pwin_t.unsqueeze_dim(1),
                ],
                1,
            )
            .reshape([chunk_n * 4]);
            let opp_flat = Tensor::cat(vec![opp_act_f, opp_lp_f], 1).reshape([local_lim * 2]);
            let mut combined: Vec<f32> = Tensor::cat(vec![self_flat, opp_flat], 0)
                .into_data()
                .try_to_vec()
                .unwrap();
            let (self_part, opp_part) = combined.split_at_mut(chunk_n * 4);
            for (local_i, &next_actor) in step_out.next_actors.iter().enumerate().take(local_lim) {
                if next_actor != ((env_offset + local_i) % 2) as u8 {
                    self_part[local_i * 4] = opp_part[local_i * 2];
                    self_part[local_i * 4 + 1] = opp_part[local_i * 2 + 1];
                }
            }
            combined.truncate(chunk_n * 4);
            combined
        } else {
            Tensor::cat(
                vec![
                    act_f_t,
                    chosen_lp_t,
                    val_t.unsqueeze_dim(1),
                    pwin_t.unsqueeze_dim(1),
                ],
                1,
            )
            .into_data()
            .try_to_vec()
            .unwrap()
        }
    } else {
        if active_opps.len() > 1 && pfsp_envs > env_offset {
            let num_opps = active_opps.len();
            let local_lim = (pfsp_envs - env_offset).min(chunk_n);
            for (opp_slot, &pool_idx) in active_opps.iter().enumerate() {
                scratch.opp_indices.clear();
                for (local_i, &next_actor) in
                    step_out.next_actors.iter().enumerate().take(local_lim)
                {
                    let global_i = env_offset + local_i;
                    if global_i % num_opps == opp_slot && next_actor != (global_i % 2) as u8 {
                        scratch.opp_indices.push(local_i as i32);
                    }
                }
                if scratch.opp_indices.is_empty() {
                    continue;
                }
                let opp_net = &pool.get(pool_idx).net;
                let idx_t =
                    Tensor::<1, Int>::from_data(scratch.opp_indices.as_slice(), infer_device);
                let opp_obs = obs_t.clone().select(0, idx_t.clone());
                let opp_tok = tok_t.clone().select(0, idx_t.clone());
                let opp_eq = eq_t.clone().select(0, idx_t.clone());
                let opp_msk = msk_t.clone().select(0, idx_t);
                let (olp, _) = opp_net.forward_policy(opp_obs, opp_tok, opp_eq, opp_msk.clone());
                let (opp_act_f, opp_lp_f) = sample_gumbel_on_device(olp, opp_msk, infer_device);

                let is_opp = &mut scratch.is_opp_host[..chunk_n];
                let gather = &mut scratch.gather_idx[..chunk_n];
                is_opp.fill(0.0);
                gather.fill(0);
                for (slot_pos, &li) in scratch.opp_indices.iter().enumerate() {
                    let uli = li as usize;
                    is_opp[uli] = 1.0;
                    gather[uli] = slot_pos as i32;
                }
                let use_opp = Tensor::<1>::from_data(&*is_opp, infer_device).reshape([chunk_n, 1]);
                let keep_self = use_opp.clone().neg().add_scalar(1.0f32);
                let g_idx = Tensor::<1, Int>::from_data(&*gather, infer_device);
                let opp_act_full = opp_act_f.select(0, g_idx.clone());
                let opp_lp_full = opp_lp_f.select(0, g_idx);

                act_f_t = act_f_t * keep_self.clone() + opp_act_full * use_opp.clone();
                chosen_lp_t = chosen_lp_t * keep_self + opp_lp_full * use_opp;
            }
        }

        Tensor::cat(
            vec![
                act_f_t,
                chosen_lp_t,
                val_t.unsqueeze_dim(1),
                pwin_t.unsqueeze_dim(1),
            ],
            1,
        )
        .into_data()
        .try_to_vec()
        .unwrap()
    };

    ChunkInferResult {
        obs_t,
        tok_t,
        eq_t,
        priv_t,
        mask_t: msk_t,
        old_lp_t,
        packed_vec,
    }
}

// ============================================================================
// Main SOTA v4.0 Training Loop
// ============================================================================

pub fn run_ppo_training(cfg: &PpoConfig, infer_device: &Device) {
    use std::io::Write;
    let deck_pool = resolve_deck_pool(cfg.decks_path.as_deref());
    let focus_pool = cfg.focus_decks_path.as_deref().map(resolve_focus_deck_pool);
    let train_device = {
        let d = Device::autodiff(infer_device.clone());
        if cfg.grad_checkpoint {
            d.gradient_checkpointing()
        } else {
            d
        }
    };
    let net_cfg = RetaimNetConfig::new()
        .with_vocab_size(VOCAB_SIZE)
        .with_d_model(cfg.d_model)
        .with_n_heads(cfg.n_heads)
        .with_n_layers(cfg.n_layers)
        .with_use_relu_sq(cfg.use_relu_sq);

    // Disable Burn's per-param clip — we apply true Zero-Sync GPU Global L2 Clipping (`0.5`)!
    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();

    let mut start_update = 0usize;
    let mut global_steps = 0usize;
    let mut ema_adv_std = 0.5f32;
    let mut resumed_rnad_path: Option<String> = None;
    let mut resumed_ema_path: Option<String> = None;
    let mut resumed_pfsp_state: Option<(String, serde_json::Value)> = None;

    let mut model = match cfg.resume_path.as_deref() {
        Some(path) => {
            println!("[Retaim SOTA-v5.0 Burn-RL] Resuming full training state from {path}");
            let stem = ckpt_stem(path);
            let state_path = format!("{stem}.state.json");
            let expected_vocab_hash = format!("{VOCAB_HASH:#018x}");
            if let Ok(raw) = std::fs::read_to_string(&state_path)
                && let Ok(st) = serde_json::from_str::<serde_json::Value>(&raw)
            {
                if let Some(d_saved) = st["arch_cfg"]["d_model"].as_u64() {
                    assert_eq!(
                        d_saved as usize, cfg.d_model,
                        "resume d_model mismatch ({d_saved} vs {})",
                        cfg.d_model
                    );
                }
                if let Some(h_saved) = st["arch_cfg"]["n_heads"].as_u64() {
                    assert_eq!(
                        h_saved as usize, cfg.n_heads,
                        "resume n_heads mismatch ({h_saved} vs {})",
                        cfg.n_heads
                    );
                }
                if let Some(l_saved) = st["arch_cfg"]["n_layers"].as_u64() {
                    assert_eq!(
                        l_saved as usize, cfg.n_layers,
                        "resume n_layers mismatch ({l_saved} vs {})",
                        cfg.n_layers
                    );
                }
                if let Some(rsq_saved) = st["arch_cfg"]["use_relu_sq"].as_bool() {
                    assert_eq!(
                        rsq_saved, cfg.use_relu_sq,
                        "resume use_relu_sq mismatch ({rsq_saved} vs {})",
                        cfg.use_relu_sq
                    );
                }
                if let Some(sh) = st["arch_cfg"]["vocab_hash"]
                    .as_str()
                    .or_else(|| st["vocab_hash"].as_str())
                    && sh != expected_vocab_hash
                {
                    eprintln!(
                        "[warn] resume vocab_hash mismatch (saved={sh} vs current={expected_vocab_hash})"
                    );
                }
                start_update = st["update"].as_u64().unwrap_or(0) as usize;
                global_steps = st["global_steps"].as_u64().unwrap_or(0) as usize;
                if let Some(eas) = st["ema_adv_std"].as_f64()
                    && eas.is_finite()
                    && eas > 0.0
                {
                    ema_adv_std = eas as f32;
                }
                if st.get("pfsp_pool").is_some() {
                    resumed_pfsp_state = Some((stem.to_string(), st["pfsp_pool"].clone()));
                }
                println!(
                    "  -> Restored state.json (update={start_update}, global_steps={global_steps}, ema_adv_std={ema_adv_std:.3})"
                );
            }
            let optim_path = format!("{stem}.optim.mpk");
            if Path::new(&optim_path).exists() {
                match optim.clone().load(&optim_path) {
                    Ok(loaded) => {
                        optim = loaded;
                        println!("  -> Restored AdamW optimizer state from {optim_path}");
                    }
                    Err(e) => eprintln!("[warn] failed to load optimizer {optim_path}: {e}"),
                }
            }
            let rnad_path = format!("{stem}.rnad.mpk");
            if Path::new(&rnad_path).exists() {
                resumed_rnad_path = Some(rnad_path);
            }
            let ema_path = format!("{stem}.ema.bpk");
            if Path::new(&ema_path).exists() {
                resumed_ema_path = Some(ema_path);
            }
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

    let mut ema_model: Option<RetaimNet> = if cfg.ema_decay > 0.0 {
        let loaded = if let Some(ref epath) = resumed_ema_path {
            println!("  -> Restored FP32 EMA policy weights from {epath}");
            load_checkpoint(&net_cfg, epath, infer_device)
        } else {
            model.valid().to_device(infer_device)
        };
        Some(loaded.cast_float_dtype(FloatDType::F32))
    } else {
        None
    };

    let mut reg_net_infer = if let Some(ref rpath) = resumed_rnad_path {
        let loaded = load_checkpoint(&net_cfg, rpath, infer_device);
        if cfg.infer_dtype != FloatDType::F32 {
            loaded.cast_float_dtype(cfg.infer_dtype)
        } else {
            loaded
        }
    } else {
        make_infer_net(&model)
    };

    let n = cfg.num_envs.max(1);
    let mut env = RustBatchEnv::with_focus_decks(
        n,
        cfg.seed,
        cfg.hp_shaping,
        deck_pool.clone(),
        cfg.mix_random,
        focus_pool.clone(),
        cfg.focus_ratio,
    );
    env.set_gamma(cfg.gamma);
    env.set_mutate_ratio(cfg.mutate_ratio);

    let use_ping_pong = match std::env::var("RETAIM_PINGPONG").as_deref() {
        Ok("0") | Ok("false") => false,
        Ok("1") | Ok("true") => n >= 2 && n.is_multiple_of(2),
        _ => cfg!(feature = "cuda") && n >= 512 && n.is_multiple_of(2),
    };
    let profile = std::env::var_os("RETAIM_PROFILE").is_some();
    let half = n / 2;
    let pack_bf16 = cfg.infer_dtype == FloatDType::BF16;

    let mut step_out = StepBatchOut::new_with_bf16(n, pack_bf16);
    let mut step_out_a =
        StepBatchOut::new_with_bf16(if use_ping_pong { half } else { 1 }, pack_bf16);
    let mut step_out_b =
        StepBatchOut::new_with_bf16(if use_ping_pong { half } else { 1 }, pack_bf16);
    if use_ping_pong {
        env.reset_range_into(0..half, &mut step_out_a);
        env.reset_range_into(half..n, &mut step_out_b);
    } else {
        env.reset_all_into(&mut step_out);
    }

    let mut acts = vec![IDX_DECLARE_END; n];
    let mut rng = MinStdRng::new(cfg.seed.wrapping_mul(997) + 17);

    let mut pool = StratifiedPfspPool::new(cfg.pfsp_pool_size);
    if let Some((ref rstem, ref pfsp_val)) = resumed_pfsp_state {
        let restored =
            pool.load_from_state(rstem, pfsp_val, &net_cfg, infer_device, cfg.infer_dtype);
        if restored > 0 {
            let pm = pool.meta();
            println!(
                "  -> Restored PFSP league pool ({restored} snapshots: a{} r{} n{})",
                pm.num_anchors, pm.num_reservoir, pm.num_recent
            );
        }
    }
    let pfsp_envs = n / 4;

    let t_steps = cfg.rollout_steps.max(1);
    let batch_total = n * t_steps;
    let total_target_steps = global_steps + cfg.total_updates * batch_total;
    let belief_col_w_data: [f32; 32] = {
        let mut w = [0.0f32; 32];
        for slot in &mut w[0..8] {
            *slot = 1.0 / 8.0;
        }
        for slot in &mut w[8..32] {
            *slot = 1.0 / 24.0;
        }
        w
    };
    let belief_col_w =
        Tensor::<1>::from_data(belief_col_w_data.as_slice(), &train_device).reshape([1, 32]);
    let hl_bin_centers_data: [f32; HL_NUM_BINS] = {
        let step = (HL_VMAX - HL_VMIN) / ((HL_NUM_BINS - 1) as f32);
        let mut c = [0.0f32; HL_NUM_BINS];
        for (i, slot) in c.iter_mut().enumerate() {
            *slot = HL_VMIN + (i as f32) * step;
        }
        c
    };
    let hl_bin_centers = Tensor::<1>::from_data(hl_bin_centers_data.as_slice(), &train_device)
        .reshape([1, HL_NUM_BINS]);
    let use_rnad = cfg.rnad_eta > 0.0;
    let use_amp = cfg.infer_dtype != FloatDType::F32
        && ((cfg!(feature = "metal") && cfg.infer_dtype == FloatDType::F16)
            || (cfg!(feature = "cuda") && cfg.infer_dtype != FloatDType::F32));
    let amp_loss_scale: f32 = if use_amp && cfg.infer_dtype == FloatDType::F16 {
        128.0
    } else {
        1.0
    };

    // GPU-resident rollout step tensors (obs/priv stored in `infer_dtype` -> halves VRAM!)
    let step_vec_cap = if use_ping_pong { t_steps * 2 } else { t_steps };
    let mut gpu_obs_steps: Vec<Tensor<2>> = Vec::with_capacity(step_vec_cap);
    let mut gpu_tok_steps: Vec<Tensor<2, Int>> = Vec::with_capacity(step_vec_cap);
    let mut gpu_eq_steps: Vec<Tensor<2, Int>> = Vec::with_capacity(step_vec_cap);
    let mut gpu_priv_steps: Vec<Tensor<2>> = Vec::with_capacity(step_vec_cap);
    let mut gpu_mask_steps: Vec<Tensor<2>> = Vec::with_capacity(step_vec_cap);
    let mut gpu_old_lp_steps: Vec<Tensor<2>> = Vec::with_capacity(step_vec_cap);

    let mut act_buf = vec![0i32; batch_total];
    let mut logp_buf = vec![0.0f32; batch_total];
    let mut val_buf = vec![0.0f32; batch_total];
    let mut pwin_buf = vec![0.5f32; batch_total];
    let mut rew_buf = vec![0.0f32; batch_total];
    let mut done_buf = vec![false; batch_total];
    let mut winner_buf = vec![255u8; batch_total];
    let mut actor_id_buf = vec![0u8; batch_total];
    let mut learner_mask_buf = vec![1.0f32; batch_total];
    let mut sp_mask_buf = vec![1.0f32; batch_total];
    let mut cur_round_buf = vec![0u16; batch_total];
    let mut cur_hp_diff_buf = vec![0i16; batch_total];
    let mut cur_alive_buf = vec![0x3Fu8; batch_total];
    let mut fin_hp_diff_buf = vec![0i16; batch_total];
    let mut fin_alive_buf = vec![0u8; batch_total];

    let mut advantages = vec![0.0f32; batch_total];
    let mut returns = vec![0.0f32; batch_total];
    let mut z_targets = vec![0.5f32; batch_total];
    let mut aux_valid_buf = vec![0.0f32; batch_total];
    let mut aux_eor_hp_buf = vec![0.0f32; batch_total];
    let mut aux_eor_ko_buf = vec![0.0f32; batch_total * 2];
    let mut aux_char_surv_buf = vec![0.0f32; batch_total * 6];
    // Packed `[B, 9]`: [old_lp, old_val, norm_adv, ret, z_target, learner_mask, sp_mask, aux_valid, aux_eor_hp]
    let mut packed_targets_host = vec![0.0f32; batch_total * 9];
    let mut last_gae = vec![0.0f32; n];
    let mut perm: Vec<i32> = (0..batch_total as i32).collect();
    let mut rollout_scratch = RolloutScratch::new(n);

    let mut reg_matches_infer = resumed_rnad_path.is_none();
    let start_time = Instant::now();
    let total_target_updates = start_update + cfg.total_updates;

    let focus_desc = focus_pool
        .as_ref()
        .map(|fp| {
            format!(
                " | focus={} ({}, ratio={:.2})",
                fp.source,
                fp.len(),
                cfg.focus_ratio
            )
        })
        .unwrap_or_default();
    println!(
        "[Retaim SOTA-v5.0 Burn-RL] CompactCore32+Ctx64 | HL-Gauss+EOR+EMA+Exploiter | RB-RNaD+PPO+StratPFSP | device={infer_device:?} | infer={:?} | amp={use_amp} | ckpt={} | relu_sq={} | ema={:.3} | pingpong={use_ping_pong} | envs={n} | T={t_steps} | mb={} | d={} h={} L={} | rnad_eta={} | decks={} ({}) mix_random={:.2}{focus_desc}",
        cfg.infer_dtype,
        cfg.grad_checkpoint,
        cfg.use_relu_sq,
        cfg.ema_decay,
        cfg.minibatch_size,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.rnad_eta,
        deck_pool.source,
        deck_pool.len(),
        cfg.mix_random,
    );

    let save_stem = ckpt_stem(&cfg.save_path);
    let metrics_path = format!("{save_stem}.metrics.jsonl");
    if let Some(parent) = Path::new(&metrics_path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut metrics_file = std::fs::OpenOptions::new()
        .create(true)
        .append(cfg.resume_path.is_some())
        .truncate(cfg.resume_path.is_none())
        .write(true)
        .open(&metrics_path)
        .ok()
        .map(std::io::BufWriter::new);
    let mut write_metric = |val: &serde_json::Value| {
        if let Some(ref mut w) = metrics_file
            && serde_json::to_writer(&mut *w, val).is_ok()
            && w.write_all(b"\n").is_ok()
        {
            let _ = w.flush();
        }
    };
    write_metric(&serde_json::json!({
        "type": "config",
        "arch": ARCH_NAME,
        "vocab_hash": format!("{VOCAB_HASH:#018x}"),
        "num_entity_tokens": NUM_ENTITY_TOKENS,
        "actor_obs_dim": ACTOR_OBS_DIM,
        "envs": n,
        "rollout_steps": t_steps,
        "minibatch": cfg.minibatch_size,
        "epochs": cfg.ppo_epochs,
        "lr": cfg.lr,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "use_relu_sq": cfg.use_relu_sq,
        "grad_checkpoint": cfg.grad_checkpoint,
        "ema_decay": cfg.ema_decay,
        "exploiter_ratio": cfg.exploiter_ratio,
        "rnad_eta": cfg.rnad_eta,
        "rnad_sync_every": cfg.rnad_sync_every,
        "decks_source": deck_pool.source,
        "num_decks": deck_pool.len(),
        "focus_decks": cfg.focus_decks_path,
        "focus_count": focus_pool.as_ref().map_or(0, |fp| fp.len()),
        "focus_ratio": if focus_pool.is_some() { cfg.focus_ratio } else { 0.0 },
        "mix_random": cfg.mix_random,
        "start_update": start_update,
        "total_target_updates": total_target_updates,
        "infer_dtype": format!("{:?}", cfg.infer_dtype),
        "amp": use_amp,
    }));

    let focus_archetype_pools: Vec<(&'static str, DeckPool)> = if focus_pool.is_some() {
        ["linnea", "lunar-bloom", "kaveh", "cryo-dendro", "freeze"]
            .into_iter()
            .filter_map(|tag| {
                let subset: Vec<OwnedDeckSpec> = deck_pool
                    .decks
                    .iter()
                    .filter(|d| d.tags.iter().any(|t| t == tag))
                    .cloned()
                    .collect();
                if subset.is_empty() {
                    return None;
                }
                DeckPool::from_owned(format!("arch:{tag}"), subset)
                    .ok()
                    .map(|p| (tag, p))
            })
            .collect()
    } else {
        Vec::new()
    };

    let stop_requested = Arc::new(AtomicBool::new(false));
    {
        let flag = Arc::clone(&stop_requested);
        let _ = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        });
    }
    let mut last_update = start_update;

    for local_upd in 1..=cfg.total_updates {
        let update = start_update + local_upd;
        last_update = update;
        let should_log =
            cfg.log_every > 0 && (local_upd == 1 || update.is_multiple_of(cfg.log_every));

        let progress = ((update - 1) as f64) / (total_target_updates.max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        let cur_lr = if start_update == 0 && cfg.total_updates >= 50 && update <= 25 {
            cfg.lr * (update as f64 / 25.0)
        } else {
            cfg.lr * (0.1 + 0.9 * cosine)
        };
        let cur_ent_coef = cfg.ent_coef * (0.15 + 0.85 * cosine as f32);

        // Linearly anneal potential-based `hp_shaping` -> 0.0 over first 25M absolute steps
        // (and disable immediately on `--resume`).
        let shape_scale = if cfg.resume_path.is_some() || global_steps >= HP_SHAPING_DECAY_STEPS {
            0.0
        } else {
            (1.0 - (global_steps as f32) / (HP_SHAPING_DECAY_STEPS as f32)).clamp(0.0, 1.0)
        };
        env.set_hp_shaping(cfg.hp_shaping * shape_scale);

        if use_rnad
            && cfg.rnad_sync_every > 0
            && update > 1
            && (update - 1).is_multiple_of(cfg.rnad_sync_every)
        {
            reg_net_infer = make_infer_net(&model);
            reg_matches_infer = true;
        }

        let infer_net = make_infer_net(&model);
        let max_active_opps = MAX_ACTIVE_PFSP_OPPS;
        let active_opps = if pfsp_envs > 0 && !pool.is_empty() {
            let use_exploiter = focus_pool.is_some()
                && cfg.exploiter_ratio > 0.0
                && (rng.next_u32() as f32 / 2_147_483_647.0) < cfg.exploiter_ratio;
            if use_exploiter && let Some(hard_idx) = pool.pick_hardest_focus_opponent() {
                vec![hard_idx]
            } else {
                pool.sample_active_opponents(max_active_opps, &mut rng)
            }
        } else {
            Vec::new()
        };
        let has_pfsp = !active_opps.is_empty();
        let mut pfsp_opp_wins = vec![0.0f32; active_opps.len()];
        let mut pfsp_opp_games = vec![0.0f32; active_opps.len()];
        let mut pfsp_opp_focus_wins = vec![0.0f32; active_opps.len()];
        let mut pfsp_opp_focus_games = vec![0.0f32; active_opps.len()];
        let mut pfsp_opp_gen_wins = vec![0.0f32; active_opps.len()];
        let mut pfsp_opp_gen_games = vec![0.0f32; active_opps.len()];

        // ---- 1. GPU-Resident Rollout (Gated Double-Buffered Ping-Pong on CUDA >= 512 envs) ----
        let roll_t0 = Instant::now();
        let mut prof_cpu_env_ms = 0.0f64;
        let mut prof_gpu_infer_ms = 0.0f64;
        let mut games_done = 0usize;
        let mut rounds_sum = 0usize;
        let mut focus_games_first = 0usize;
        let mut focus_wins_first = 0usize;
        let mut focus_games_second = 0usize;
        let mut focus_wins_second = 0usize;

        gpu_obs_steps.clear();
        gpu_tok_steps.clear();
        gpu_eq_steps.clear();
        gpu_priv_steps.clear();
        gpu_mask_steps.clear();
        gpu_old_lp_steps.clear();

        if use_ping_pong {
            let mut acts_a = vec![IDX_DECLARE_END; half];
            let mut acts_b = vec![IDX_DECLARE_END; half];
            let mut record_half = |row_off: usize, env_off: usize, out: &StepBatchOut| {
                rew_buf[row_off..row_off + half].copy_from_slice(&out.rewards);
                done_buf[row_off..row_off + half].copy_from_slice(&out.dones);
                winner_buf[row_off..row_off + half].copy_from_slice(&out.winners);
                fin_hp_diff_buf[row_off..row_off + half].copy_from_slice(&out.finished_hp_diff_p0);
                fin_alive_buf[row_off..row_off + half]
                    .copy_from_slice(&out.finished_char_alive_bits);
                for (local_i, (((&done, &winner), &fin_round), &fin_focus)) in out
                    .dones
                    .iter()
                    .zip(out.winners.iter())
                    .zip(out.finished_rounds.iter())
                    .zip(out.finished_focus_seat.iter())
                    .enumerate()
                {
                    if done {
                        games_done += 1;
                        rounds_sum += usize::from(fin_round);
                        if fin_focus == 0 {
                            focus_games_first += 1;
                            if winner == 0 {
                                focus_wins_first += 1;
                            }
                        } else if fin_focus == 1 {
                            focus_games_second += 1;
                            if winner == 1 {
                                focus_wins_second += 1;
                            }
                        }
                        let i = env_off + local_i;
                        if has_pfsp && i < pfsp_envs {
                            let slot = i % active_opps.len();
                            let won = if winner == (i % 2) as u8 { 1.0 } else { 0.0 };
                            pfsp_opp_games[slot] += 1.0;
                            pfsp_opp_wins[slot] += won;
                            if fin_focus != 255 {
                                pfsp_opp_focus_games[slot] += 1.0;
                                pfsp_opp_focus_wins[slot] += won;
                            } else {
                                pfsp_opp_gen_games[slot] += 1.0;
                                pfsp_opp_gen_wins[slot] += won;
                            }
                        }
                    }
                }
            };

            for t in 0..t_steps {
                let row = t * n;
                // Record pre-step actors, EOR snapshot & masks for half A
                actor_id_buf[row..row + half].copy_from_slice(&step_out_a.next_actors);
                cur_round_buf[row..row + half].copy_from_slice(&step_out_a.cur_rounds);
                cur_hp_diff_buf[row..row + half].copy_from_slice(&step_out_a.cur_hp_diff_p0);
                cur_alive_buf[row..row + half].copy_from_slice(&step_out_a.cur_char_alive_bits);
                for i in 0..half {
                    let is_pfsp_env = has_pfsp && i < pfsp_envs;
                    let is_pfsp_opp = is_pfsp_env && actor_id_buf[row + i] != (i % 2) as u8;
                    learner_mask_buf[row + i] = if is_pfsp_opp { 0.0 } else { 1.0 };
                    sp_mask_buf[row + i] = if is_pfsp_env { 0.0 } else { 1.0 };
                }

                // Overlap CPU step of (t - 1)'s half B with GPU inference of t's half A!
                let res_a = if t > 0 {
                    let ra = std::thread::scope(|s| {
                        let cpu_h = s.spawn(|| {
                            env.step_range_into(half..n, &acts_b, &mut step_out_b);
                        });
                        let ra = infer_rollout_chunk(
                            &step_out_a,
                            0,
                            half,
                            pfsp_envs,
                            &active_opps,
                            &pool,
                            &infer_net,
                            infer_device,
                            cfg.infer_dtype,
                            use_rnad,
                            &mut rollout_scratch,
                        );
                        cpu_h.join().expect("half-B CPU step thread panicked");
                        ra
                    });
                    record_half((t - 1) * n + half, half, &step_out_b);
                    ra
                } else {
                    infer_rollout_chunk(
                        &step_out_a,
                        0,
                        half,
                        pfsp_envs,
                        &active_opps,
                        &pool,
                        &infer_net,
                        infer_device,
                        cfg.infer_dtype,
                        use_rnad,
                        &mut rollout_scratch,
                    )
                };
                for (i, slot) in acts_a.iter_mut().enumerate() {
                    let a = (res_a.packed_vec[i * 4].round() as usize).min(ACTION_SPACE_SIZE - 1);
                    *slot = a;
                    act_buf[row + i] = a as i32;
                    logp_buf[row + i] = res_a.packed_vec[i * 4 + 1];
                    val_buf[row + i] = res_a.packed_vec[i * 4 + 2];
                    pwin_buf[row + i] = res_a.packed_vec[i * 4 + 3].clamp(0.0, 1.0);
                }

                // Record pre-step actors, EOR snapshot & masks for half B (now updated from t - 1's step)
                actor_id_buf[row + half..row + n].copy_from_slice(&step_out_b.next_actors);
                cur_round_buf[row + half..row + n].copy_from_slice(&step_out_b.cur_rounds);
                cur_hp_diff_buf[row + half..row + n].copy_from_slice(&step_out_b.cur_hp_diff_p0);
                cur_alive_buf[row + half..row + n].copy_from_slice(&step_out_b.cur_char_alive_bits);
                for local_i in 0..half {
                    let i = half + local_i;
                    let is_pfsp_env = has_pfsp && i < pfsp_envs;
                    let is_pfsp_opp = is_pfsp_env && actor_id_buf[row + i] != (i % 2) as u8;
                    learner_mask_buf[row + i] = if is_pfsp_opp { 0.0 } else { 1.0 };
                    sp_mask_buf[row + i] = if is_pfsp_env { 0.0 } else { 1.0 };
                }

                // Overlap CPU step of t's half A with GPU inference of t's half B!
                let res_b = std::thread::scope(|s| {
                    let cpu_h = s.spawn(|| {
                        env.step_range_into(0..half, &acts_a, &mut step_out_a);
                    });
                    let rb = infer_rollout_chunk(
                        &step_out_b,
                        half,
                        half,
                        pfsp_envs,
                        &active_opps,
                        &pool,
                        &infer_net,
                        infer_device,
                        cfg.infer_dtype,
                        use_rnad,
                        &mut rollout_scratch,
                    );
                    cpu_h.join().expect("half-A CPU step thread panicked");
                    rb
                });
                record_half(row, 0, &step_out_a);

                for (i, slot) in acts_b.iter_mut().enumerate() {
                    let a = (res_b.packed_vec[i * 4].round() as usize).min(ACTION_SPACE_SIZE - 1);
                    *slot = a;
                    act_buf[row + half + i] = a as i32;
                    logp_buf[row + half + i] = res_b.packed_vec[i * 4 + 1];
                    val_buf[row + half + i] = res_b.packed_vec[i * 4 + 2];
                    pwin_buf[row + half + i] = res_b.packed_vec[i * 4 + 3].clamp(0.0, 1.0);
                }

                // Push half A then half B directly (single final Tensor::cat avoids 768 rollout cats/upd!)
                gpu_obs_steps.push(res_a.obs_t);
                gpu_obs_steps.push(res_b.obs_t);
                gpu_tok_steps.push(res_a.tok_t);
                gpu_tok_steps.push(res_b.tok_t);
                gpu_eq_steps.push(res_a.eq_t);
                gpu_eq_steps.push(res_b.eq_t);
                gpu_priv_steps.push(res_a.priv_t);
                gpu_priv_steps.push(res_b.priv_t);
                gpu_mask_steps.push(res_a.mask_t);
                gpu_mask_steps.push(res_b.mask_t);
                if let (Some(la), Some(lb)) = (res_a.old_lp_t, res_b.old_lp_t) {
                    gpu_old_lp_steps.push(la);
                    gpu_old_lp_steps.push(lb);
                }
            }
            if t_steps > 0 {
                env.step_range_into(half..n, &acts_b, &mut step_out_b);
                record_half((t_steps - 1) * n + half, half, &step_out_b);
            }
        } else {
            for t in 0..t_steps {
                let row = t * n;
                actor_id_buf[row..row + n].copy_from_slice(&step_out.next_actors);
                cur_round_buf[row..row + n].copy_from_slice(&step_out.cur_rounds);
                cur_hp_diff_buf[row..row + n].copy_from_slice(&step_out.cur_hp_diff_p0);
                cur_alive_buf[row..row + n].copy_from_slice(&step_out.cur_char_alive_bits);
                for i in 0..n {
                    let is_pfsp_env = has_pfsp && i < pfsp_envs;
                    let is_pfsp_opp = is_pfsp_env && step_out.next_actors[i] != (i % 2) as u8;
                    learner_mask_buf[row + i] = if is_pfsp_opp { 0.0 } else { 1.0 };
                    sp_mask_buf[row + i] = if is_pfsp_env { 0.0 } else { 1.0 };
                }

                let t_inf0 = Instant::now();
                let res = infer_rollout_chunk(
                    &step_out,
                    0,
                    n,
                    pfsp_envs,
                    &active_opps,
                    &pool,
                    &infer_net,
                    infer_device,
                    cfg.infer_dtype,
                    use_rnad,
                    &mut rollout_scratch,
                );
                if profile {
                    prof_gpu_infer_ms += t_inf0.elapsed().as_secs_f64() * 1000.0;
                }

                gpu_obs_steps.push(res.obs_t);
                gpu_tok_steps.push(res.tok_t);
                gpu_eq_steps.push(res.eq_t);
                gpu_priv_steps.push(res.priv_t);
                gpu_mask_steps.push(res.mask_t);
                if let Some(lp_old) = res.old_lp_t {
                    gpu_old_lp_steps.push(lp_old);
                }

                for (i, slot) in acts.iter_mut().enumerate() {
                    let a = (res.packed_vec[i * 4].round() as usize).min(ACTION_SPACE_SIZE - 1);
                    *slot = a;
                    act_buf[row + i] = a as i32;
                    logp_buf[row + i] = res.packed_vec[i * 4 + 1];
                    val_buf[row + i] = res.packed_vec[i * 4 + 2];
                    pwin_buf[row + i] = res.packed_vec[i * 4 + 3].clamp(0.0, 1.0);
                }

                let t_cpu0 = Instant::now();
                env.step_batch_into(&acts, &mut step_out);
                if profile {
                    prof_cpu_env_ms += t_cpu0.elapsed().as_secs_f64() * 1000.0;
                }
                rew_buf[row..row + n].copy_from_slice(&step_out.rewards);
                done_buf[row..row + n].copy_from_slice(&step_out.dones);
                winner_buf[row..row + n].copy_from_slice(&step_out.winners);
                fin_hp_diff_buf[row..row + n].copy_from_slice(&step_out.finished_hp_diff_p0);
                fin_alive_buf[row..row + n].copy_from_slice(&step_out.finished_char_alive_bits);
                for (i, (((&done, &winner), &fin_round), &fin_focus)) in step_out
                    .dones
                    .iter()
                    .zip(step_out.winners.iter())
                    .zip(step_out.finished_rounds.iter())
                    .zip(step_out.finished_focus_seat.iter())
                    .enumerate()
                {
                    if done {
                        games_done += 1;
                        rounds_sum += usize::from(fin_round);
                        if fin_focus == 0 {
                            focus_games_first += 1;
                            if winner == 0 {
                                focus_wins_first += 1;
                            }
                        } else if fin_focus == 1 {
                            focus_games_second += 1;
                            if winner == 1 {
                                focus_wins_second += 1;
                            }
                        }
                        if has_pfsp && i < pfsp_envs {
                            let slot = i % active_opps.len();
                            let won = if winner == (i % 2) as u8 { 1.0 } else { 0.0 };
                            pfsp_opp_games[slot] += 1.0;
                            pfsp_opp_wins[slot] += won;
                            if fin_focus != 255 {
                                pfsp_opp_focus_games[slot] += 1.0;
                                pfsp_opp_focus_wins[slot] += won;
                            } else {
                                pfsp_opp_gen_games[slot] += 1.0;
                                pfsp_opp_gen_wins[slot] += won;
                            }
                        }
                    }
                }
            }
        }

        // Update EMA win-rate stats for every active stratified PFSP opponent
        for (slot, &pool_idx) in active_opps.iter().enumerate() {
            if pfsp_opp_games[slot] > 0.0 {
                let entry = pool.get_mut(pool_idx);
                entry.record_batch(
                    pfsp_opp_wins[slot],
                    pfsp_opp_games[slot],
                    pfsp_opp_focus_wins[slot],
                    pfsp_opp_focus_games[slot],
                    pfsp_opp_gen_wins[slot],
                    pfsp_opp_gen_games[slot],
                );
            }
        }
        global_steps += batch_total;
        let roll_ms = roll_t0.elapsed().as_secs_f64() * 1000.0;

        // ---- 2. Rao-Blackwellized Exact Single-Counted R-NaD + GAE ----
        let opt_t0 = Instant::now();
        let t_cat0 = Instant::now();
        let all_obs_inf = Tensor::cat(std::mem::take(&mut gpu_obs_steps), 0);
        let all_tok_inf = Tensor::cat(std::mem::take(&mut gpu_tok_steps), 0);
        let all_eq_inf = Tensor::cat(std::mem::take(&mut gpu_eq_steps), 0);
        let all_priv_inf = Tensor::cat(std::mem::take(&mut gpu_priv_steps), 0);
        let all_mask_inf = Tensor::cat(std::mem::take(&mut gpu_mask_steps), 0);
        if profile {
            let _ = all_mask_inf
                .clone()
                .slice([0..1, 0..1])
                .cast(FloatDType::F32)
                .into_scalar::<f32>();
        }
        let prof_cat_ms = t_cat0.elapsed().as_secs_f64() * 1000.0;

        let t_rnad0 = Instant::now();
        let all_reg_lp: Option<Tensor<2>> = if use_rnad {
            let all_old_lp_inf = Tensor::cat(std::mem::take(&mut gpu_old_lp_steps), 0);
            if reg_matches_infer {
                // `pi_reg == pi_old`: state-level KL is identically 0, skip reference forward & D2H.
                Some(all_old_lp_inf.to_device(&train_device))
            } else {
                let skip_pfsp = has_pfsp && pfsp_envs > 0 && pfsp_envs < n;
                let (sp_start, sp_n, sp_total) = if skip_pfsp {
                    (pfsp_envs, n - pfsp_envs, t_steps * (n - pfsp_envs))
                } else {
                    (0, n, batch_total)
                };
                let (obs_sp, tok_sp, eq_sp, mask_sp, old_lp_sp) = if skip_pfsp {
                    (
                        all_obs_inf
                            .clone()
                            .reshape([t_steps, n, ACTOR_OBS_DIM])
                            .slice([0..t_steps, sp_start..n, 0..ACTOR_OBS_DIM])
                            .reshape([sp_total, ACTOR_OBS_DIM]),
                        all_tok_inf
                            .clone()
                            .reshape([t_steps, n, NUM_ENTITY_TOKENS])
                            .slice([0..t_steps, sp_start..n, 0..NUM_ENTITY_TOKENS])
                            .reshape([sp_total, NUM_ENTITY_TOKENS]),
                        all_eq_inf
                            .clone()
                            .reshape([t_steps, n, CHAR_EQUIP_SLOTS])
                            .slice([0..t_steps, sp_start..n, 0..CHAR_EQUIP_SLOTS])
                            .reshape([sp_total, CHAR_EQUIP_SLOTS]),
                        all_mask_inf
                            .clone()
                            .reshape([t_steps, n, ACTION_SPACE_SIZE])
                            .slice([0..t_steps, sp_start..n, 0..ACTION_SPACE_SIZE])
                            .reshape([sp_total, ACTION_SPACE_SIZE]),
                        all_old_lp_inf
                            .reshape([t_steps, n, ACTION_SPACE_SIZE])
                            .slice([0..t_steps, sp_start..n, 0..ACTION_SPACE_SIZE])
                            .reshape([sp_total, ACTION_SPACE_SIZE]),
                    )
                } else {
                    (
                        all_obs_inf.clone(),
                        all_tok_inf.clone(),
                        all_eq_inf.clone(),
                        all_mask_inf.clone(),
                        all_old_lp_inf,
                    )
                };

                let rnad_chunk_cfg = {
                    static RNAD_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    *RNAD_CHUNK.get_or_init(|| {
                        std::env::var("RETAIM_RNAD_CHUNK")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(2048)
                            .max(256)
                    })
                };
                let chunk_sz = rnad_chunk_cfg.min(sp_total);
                let mut reg_chunks = Vec::with_capacity(sp_total.div_ceil(chunk_sz));
                let mut kl_chunks = Vec::with_capacity(sp_total.div_ceil(chunk_sz));
                let mut start = 0usize;
                while start < sp_total {
                    let end = (start + chunk_sz).min(sp_total);
                    let o_i = obs_sp.clone().slice([start..end, 0..ACTOR_OBS_DIM]);
                    let t_i = tok_sp.clone().slice([start..end, 0..NUM_ENTITY_TOKENS]);
                    let eq_i = eq_sp.clone().slice([start..end, 0..CHAR_EQUIP_SLOTS]);
                    let m_i = mask_sp.clone().slice([start..end, 0..ACTION_SPACE_SIZE]);
                    let (reg_lp_i, _) = reg_net_infer.forward_policy(o_i, t_i, eq_i, m_i.clone());

                    // State-level exact KL: k_t = sum_a pi_old(a|s_t) * (log pi_old(a|s_t) - log pi_reg(a|s_t))
                    let mut old_lp_i = old_lp_sp.clone().slice([start..end, 0..ACTION_SPACE_SIZE]);
                    if old_lp_i.dtype() != DType::F32 {
                        old_lp_i = old_lp_i.cast(FloatDType::F32);
                    }
                    let illegal_b = m_i.clone().lower_elem(0.5);
                    let safe_old = old_lp_i.mask_fill(illegal_b.clone(), 0.0f32);
                    let safe_reg = reg_lp_i.mask_fill(illegal_b, 0.0f32);
                    let probs_old = safe_old.clone().exp() * m_i.clone();
                    let kl_i = (probs_old * (safe_old - safe_reg.clone()) * m_i)
                        .sum_dim(1)
                        .squeeze_dim::<1>(1);
                    kl_chunks.push(kl_i);

                    let reg_store = if cfg.infer_dtype != FloatDType::F32 {
                        safe_reg.cast(cfg.infer_dtype)
                    } else {
                        safe_reg
                    };
                    reg_chunks.push(reg_store);
                    start = end;
                }
                let reg_sp = Tensor::cat(reg_chunks, 0);
                let kl_old_reg_vec: Vec<f32> =
                    Tensor::cat(kl_chunks, 0).into_data().try_to_vec().unwrap();

                // Rao-Blackwellized symmetric self-play reward transform:
                // r_tilde_t = r_t + F_t - eta * m_sp_t * k_t
                // (zero action-sampling variance, symmetric zero-sum on self-play, disabled on PFSP!)
                let reg_inf = if skip_pfsp {
                    for t in 0..t_steps {
                        for j in 0..sp_n {
                            let kt = kl_old_reg_vec[t * sp_n + j];
                            if kt.is_finite() {
                                rew_buf[t * n + sp_start + j] -= cfg.rnad_eta * kt.clamp(0.0, 20.0);
                            }
                        }
                    }
                    let zeros_pfsp = Tensor::<3>::zeros(
                        [t_steps, sp_start, ACTION_SPACE_SIZE],
                        (infer_device, DType::from(cfg.infer_dtype)),
                    );
                    Tensor::cat(
                        vec![
                            zeros_pfsp,
                            reg_sp.reshape([t_steps, sp_n, ACTION_SPACE_SIZE]),
                        ],
                        1,
                    )
                    .reshape([batch_total, ACTION_SPACE_SIZE])
                } else {
                    for i in 0..batch_total {
                        let m_sp = sp_mask_buf[i];
                        let kt = kl_old_reg_vec[i];
                        if m_sp > 0.5 && kt.is_finite() {
                            rew_buf[i] -= cfg.rnad_eta * kt.clamp(0.0, 20.0);
                        }
                    }
                    reg_sp
                };
                Some(reg_inf.to_device(&train_device))
            }
        } else {
            None
        };
        let prof_rnad_ms = t_rnad0.elapsed().as_secs_f64() * 1000.0;

        // Bootstrap final oracle values + p_win probabilities (single batched forward)
        let t_boot0 = Instant::now();
        let (
            boot_obs,
            boot_priv,
            boot_tok_slice,
            boot_eq_slice,
            boot_actors,
            boot_rounds,
            boot_hp_diff,
            boot_alive,
        ) = if use_ping_pong {
            let bo = if pack_bf16 && step_out_a.has_bf16() && step_out_b.has_bf16() {
                let mut b = Vec::with_capacity(n * ACTOR_OBS_DIM * 2);
                b.extend_from_slice(&step_out_a.actor_obs_bf16);
                b.extend_from_slice(&step_out_b.actor_obs_bf16);
                Tensor::<2>::from_data(
                    TensorData::from_bytes_vec(b, [n, ACTOR_OBS_DIM], DType::BF16),
                    (infer_device, DType::BF16),
                )
            } else {
                let mut o = Vec::with_capacity(n * ACTOR_OBS_DIM);
                o.extend_from_slice(&step_out_a.actor_obs);
                o.extend_from_slice(&step_out_b.actor_obs);
                Tensor::<1>::from_data(o.as_slice(), infer_device).reshape([n, ACTOR_OBS_DIM])
            };
            let bp = if pack_bf16 && step_out_a.has_bf16() && step_out_b.has_bf16() {
                let mut b = Vec::with_capacity(n * PRIVILEGED_DIM * 2);
                b.extend_from_slice(&step_out_a.critic_priv_bf16);
                b.extend_from_slice(&step_out_b.critic_priv_bf16);
                Tensor::<2>::from_data(
                    TensorData::from_bytes_vec(b, [n, PRIVILEGED_DIM], DType::BF16),
                    (infer_device, DType::BF16),
                )
            } else {
                let mut pr = Vec::with_capacity(n * PRIVILEGED_DIM);
                pr.extend_from_slice(&step_out_a.critic_priv);
                pr.extend_from_slice(&step_out_b.critic_priv);
                Tensor::<1>::from_data(pr.as_slice(), infer_device).reshape([n, PRIVILEGED_DIM])
            };
            let mut tk = Vec::with_capacity(n * NUM_ENTITY_TOKENS);
            tk.extend_from_slice(&step_out_a.token_ids);
            tk.extend_from_slice(&step_out_b.token_ids);
            let mut eq = Vec::with_capacity(n * CHAR_EQUIP_SLOTS);
            eq.extend_from_slice(&step_out_a.char_equip_ids);
            eq.extend_from_slice(&step_out_b.char_equip_ids);
            let mut ac = Vec::with_capacity(n);
            ac.extend_from_slice(&step_out_a.next_actors);
            ac.extend_from_slice(&step_out_b.next_actors);
            let mut rd = Vec::with_capacity(n);
            rd.extend_from_slice(&step_out_a.cur_rounds);
            rd.extend_from_slice(&step_out_b.cur_rounds);
            let mut hp = Vec::with_capacity(n);
            hp.extend_from_slice(&step_out_a.cur_hp_diff_p0);
            hp.extend_from_slice(&step_out_b.cur_hp_diff_p0);
            let mut al = Vec::with_capacity(n);
            al.extend_from_slice(&step_out_a.cur_char_alive_bits);
            al.extend_from_slice(&step_out_b.cur_char_alive_bits);
            (bo, bp, tk, eq, ac, rd, hp, al)
        } else {
            let bo = if pack_bf16 && step_out.has_bf16() {
                Tensor::<2>::from_data(
                    TensorData::from_bytes_vec(
                        step_out.actor_obs_bf16.clone(),
                        [n, ACTOR_OBS_DIM],
                        DType::BF16,
                    ),
                    (infer_device, DType::BF16),
                )
            } else {
                Tensor::<1>::from_data(step_out.actor_obs.as_slice(), infer_device)
                    .reshape([n, ACTOR_OBS_DIM])
            };
            let bp = if pack_bf16 && step_out.has_bf16() {
                Tensor::<2>::from_data(
                    TensorData::from_bytes_vec(
                        step_out.critic_priv_bf16.clone(),
                        [n, PRIVILEGED_DIM],
                        DType::BF16,
                    ),
                    (infer_device, DType::BF16),
                )
            } else {
                Tensor::<1>::from_data(step_out.critic_priv.as_slice(), infer_device)
                    .reshape([n, PRIVILEGED_DIM])
            };
            (
                bo,
                bp,
                step_out.token_ids.clone(),
                step_out.char_equip_ids.clone(),
                step_out.next_actors.clone(),
                step_out.cur_rounds.clone(),
                step_out.cur_hp_diff_p0.clone(),
                step_out.cur_char_alive_bits.clone(),
            )
        };
        let boot_tok = Tensor::<1, Int>::from_data(boot_tok_slice.as_slice(), infer_device)
            .reshape([n, NUM_ENTITY_TOKENS]);
        let boot_eq = Tensor::<1, Int>::from_data(boot_eq_slice.as_slice(), infer_device)
            .reshape([n, CHAR_EQUIP_SLOTS]);
        let (next_vals_t, next_pwins_t) =
            infer_net.forward_bootstrap(boot_obs, boot_tok, boot_eq, boot_priv);
        let boot_combined: Vec<f32> = Tensor::cat(vec![next_vals_t, next_pwins_t], 0)
            .into_data()
            .try_to_vec()
            .unwrap();
        let (next_vals, next_pwins) = boot_combined.split_at(n);
        let prof_boot_ms = t_boot0.elapsed().as_secs_f64() * 1000.0;

        let t_gae0 = Instant::now();
        last_gae.fill(0.0);
        for t in (0..t_steps).rev() {
            let row = t * n;
            for (i, gae_slot) in last_gae.iter_mut().enumerate() {
                let idx = row + i;
                let non_term = if done_buf[idx] { 0.0 } else { 1.0 };
                let (nv, na) = if t == t_steps - 1 {
                    (next_vals[i], boot_actors[i])
                } else {
                    (val_buf[(t + 1) * n + i], actor_id_buf[(t + 1) * n + i])
                };
                let same_actor = na == actor_id_buf[idx];
                let sign = if same_actor { 1.0 } else { -1.0 };
                let delta = rew_buf[idx] + cfg.gamma * non_term * sign * nv - val_buf[idx];
                *gae_slot = delta + cfg.gamma * cfg.gae_lambda * non_term * sign * (*gae_slot);
                advantages[idx] = *gae_slot;
                returns[idx] = *gae_slot + val_buf[idx];

                // Exact γ=1.0 zero-sum win-probability target z_t in [0, 1]
                z_targets[idx] = if done_buf[idx] {
                    let w = winner_buf[idx];
                    if w == actor_id_buf[idx] {
                        1.0
                    } else if w == 1 - actor_id_buf[idx] {
                        0.0
                    } else {
                        0.5
                    }
                } else {
                    let z_next = if t == t_steps - 1 {
                        next_pwins[i].clamp(0.0, 1.0)
                    } else {
                        z_targets[(t + 1) * n + i]
                    };
                    if same_actor { z_next } else { 1.0 - z_next }
                };
            }
        }

        // Backward scan KataGo End-of-Round (EOR) auxiliary targets per environment
        for i in 0..n {
            let mut eor_valid = false;
            let mut eor_hp_diff_p0 = 0i16;
            let mut eor_alive_bits = 0x3Fu8;
            for t in (0..t_steps).rev() {
                let idx = t * n + i;
                if done_buf[idx] {
                    eor_valid = true;
                    eor_hp_diff_p0 = fin_hp_diff_buf[idx];
                    eor_alive_bits = fin_alive_buf[idx];
                } else {
                    let next_round = if t == t_steps - 1 {
                        boot_rounds[i]
                    } else {
                        cur_round_buf[(t + 1) * n + i]
                    };
                    if next_round > cur_round_buf[idx] {
                        eor_valid = true;
                        if t == t_steps - 1 {
                            eor_hp_diff_p0 = boot_hp_diff[i];
                            eor_alive_bits = boot_alive[i];
                        } else {
                            eor_hp_diff_p0 = cur_hp_diff_buf[(t + 1) * n + i];
                            eor_alive_bits = cur_alive_buf[(t + 1) * n + i];
                        }
                    }
                }
                if eor_valid && cur_round_buf[idx] >= 1 {
                    let actor = actor_id_buf[idx];
                    let (cur_hp_me, eor_hp_me, cur_my_al, cur_opp_al, eor_my_al, eor_opp_al) =
                        if actor == 0 {
                            (
                                cur_hp_diff_buf[idx],
                                eor_hp_diff_p0,
                                cur_alive_buf[idx] & 0x7,
                                (cur_alive_buf[idx] >> 3) & 0x7,
                                eor_alive_bits & 0x7,
                                (eor_alive_bits >> 3) & 0x7,
                            )
                        } else {
                            (
                                -cur_hp_diff_buf[idx],
                                -eor_hp_diff_p0,
                                (cur_alive_buf[idx] >> 3) & 0x7,
                                cur_alive_buf[idx] & 0x7,
                                (eor_alive_bits >> 3) & 0x7,
                                eor_alive_bits & 0x7,
                            )
                        };
                    aux_valid_buf[idx] = 1.0;
                    aux_eor_hp_buf[idx] = ((eor_hp_me - cur_hp_me) as f32 / 10.0).clamp(-3.0, 3.0);
                    aux_eor_ko_buf[idx * 2] = if (cur_my_al & !eor_my_al) != 0 {
                        1.0
                    } else {
                        0.0
                    };
                    aux_eor_ko_buf[idx * 2 + 1] = if (cur_opp_al & !eor_opp_al) != 0 {
                        1.0
                    } else {
                        0.0
                    };
                    for ci in 0..3 {
                        aux_char_surv_buf[idx * 6 + ci] = if (eor_my_al & (1 << ci)) != 0 {
                            1.0
                        } else {
                            0.0
                        };
                        aux_char_surv_buf[idx * 6 + 3 + ci] = if (eor_opp_al & (1 << ci)) != 0 {
                            1.0
                        } else {
                            0.0
                        };
                    }
                } else {
                    aux_valid_buf[idx] = 0.0;
                    aux_eor_hp_buf[idx] = 0.0;
                    aux_eor_ko_buf[idx * 2] = 0.0;
                    aux_eor_ko_buf[idx * 2 + 1] = 0.0;
                    aux_char_surv_buf[idx * 6..idx * 6 + 6].fill(0.0);
                }
            }
        }

        // Track rollout p_win Brier calibration strictly over learner transitions
        let mut brier_sum = 0.0f32;
        for i in 0..batch_total {
            let lm = learner_mask_buf[i];
            if lm > 0.5 {
                let d = pwin_buf[i] - z_targets[i];
                brier_sum += d * d;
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
        if adv_std.is_finite() && adv_std > 1e-6 {
            ema_adv_std = EMA_ADV_DECAY * ema_adv_std + (1.0 - EMA_ADV_DECAY) * adv_std;
        }
        let adv_scale = ema_adv_std.clamp(ADV_SCALE_MIN, ADV_SCALE_MAX);
        let lambda_kl = cfg.rnad_eta / adv_scale;
        let pwin_brier = brier_sum / lm_denom;
        let hl_targets_host = hl_gauss_targets_f32(&returns);
        for i in 0..batch_total {
            let lm = learner_mask_buf[i];
            let norm_adv = if lm > 0.5 {
                (advantages[i] - adv_mean) / adv_scale
            } else {
                0.0
            };
            advantages[i] = norm_adv;
            let off = i * 9;
            packed_targets_host[off] = logp_buf[i];
            packed_targets_host[off + 1] = val_buf[i];
            packed_targets_host[off + 2] = norm_adv;
            packed_targets_host[off + 3] = returns[i];
            packed_targets_host[off + 4] = z_targets[i];
            packed_targets_host[off + 5] = lm;
            packed_targets_host[off + 6] = sp_mask_buf[i];
            packed_targets_host[off + 7] = aux_valid_buf[i];
            packed_targets_host[off + 8] = aux_eor_hp_buf[i];
        }
        let prof_gae_ms = t_gae0.elapsed().as_secs_f64() * 1000.0;

        // ---- 3. Zero-Host-Copy Device Wrap + Per-Epoch Contiguous Slice Minibatches ----
        let all_obs = all_obs_inf.to_device(&train_device);
        let all_tok = all_tok_inf.to_device(&train_device);
        let all_eq = all_eq_inf.to_device(&train_device);
        let all_priv = all_priv_inf.to_device(&train_device);
        let all_mask = all_mask_inf.to_device(&train_device);
        let all_act = Tensor::<1, Int>::from_data(act_buf.as_slice(), &train_device)
            .reshape([batch_total, 1]);
        let all_targets = Tensor::<1>::from_data(packed_targets_host.as_slice(), &train_device)
            .reshape([batch_total, 9]);
        let all_hl = Tensor::<1>::from_data(hl_targets_host.as_slice(), &train_device)
            .reshape([batch_total, HL_NUM_BINS]);
        let all_aux_ko = Tensor::<1>::from_data(aux_eor_ko_buf.as_slice(), &train_device)
            .reshape([batch_total, 2]);
        let all_aux_surv = Tensor::<1>::from_data(aux_char_surv_buf.as_slice(), &train_device)
            .reshape([batch_total, 6]);

        let mut loss_acc_t: Option<Tensor<1>> = None;
        let mut pg_acc_t: Option<Tensor<1>> = None;
        let mut vo_acc_t: Option<Tensor<1>> = None;
        let mut vp_acc_t: Option<Tensor<1>> = None;
        let mut bel_acc_t: Option<Tensor<1>> = None;
        let mut aux_acc_t: Option<Tensor<1>> = None;
        let mut ent_acc_t: Option<Tensor<1>> = None;
        let mut akl_acc_t: Option<Tensor<1>> = None;
        let mut clip_acc_t: Option<Tensor<1>> = None;
        let mut rkl_acc_t: Option<Tensor<1>> = None;
        let mut vo_ev_acc_t: Option<Tensor<1>> = None;
        let mut vp_ev_acc_t: Option<Tensor<1>> = None;
        let mut gnorm_acc_t: Option<Tensor<1>> = None;
        let mut mb_count = 0usize;
        let mut prof_perm_ms = 0.0f64;
        let mut prof_fwd_ms = 0.0f64;
        let mut prof_loss_ms = 0.0f64;
        let mut prof_bwd_ms = 0.0f64;
        let mut prof_clip_ms = 0.0f64;
        let mut prof_adamw_ms = 0.0f64;

        let mb_size = cfg.minibatch_size.clamp(1, batch_total);
        for epoch in 0..cfg.ppo_epochs {
            let t_perm0 = Instant::now();
            rng.shuffle(&mut perm);
            let perm_t = Tensor::<1, Int>::from_data(perm.as_slice(), &train_device);
            let ep_obs = all_obs.clone().select(0, perm_t.clone());
            let ep_tok = all_tok.clone().select(0, perm_t.clone());
            let ep_eq = all_eq.clone().select(0, perm_t.clone());
            let ep_priv = all_priv.clone().select(0, perm_t.clone());
            let ep_mask = all_mask.clone().select(0, perm_t.clone());
            let ep_act = all_act.clone().select(0, perm_t.clone());
            let ep_targets = all_targets.clone().select(0, perm_t.clone());
            let ep_hl = all_hl.clone().select(0, perm_t.clone());
            let ep_aux_ko = all_aux_ko.clone().select(0, perm_t.clone());
            let ep_aux_surv = all_aux_surv.clone().select(0, perm_t.clone());
            let ep_reg_lp = all_reg_lp.as_ref().map(|r| r.clone().select(0, perm_t));
            if profile {
                let _ = ep_mask
                    .clone()
                    .slice([0..1, 0..1])
                    .cast(FloatDType::F32)
                    .into_scalar::<f32>();
            }
            prof_perm_ms += t_perm0.elapsed().as_secs_f64() * 1000.0;

            let mut approx_kl_acc: Option<Tensor<1>> = None;
            let mut ep_mbs = 0usize;
            let mut start = 0usize;
            while start < batch_total {
                let end = (start + mb_size).min(batch_total);
                let cur_mb = end - start;
                let obs_t = ep_obs.clone().slice([start..end, 0..ACTOR_OBS_DIM]);
                let tok_t = ep_tok.clone().slice([start..end, 0..NUM_ENTITY_TOKENS]);
                let eq_t = ep_eq.clone().slice([start..end, 0..CHAR_EQUIP_SLOTS]);
                let priv_raw = ep_priv.clone().slice([start..end, 0..PRIVILEGED_DIM]);
                let priv_t = if priv_raw.dtype() != DType::F32 {
                    priv_raw.clone().cast(FloatDType::F32)
                } else {
                    priv_raw.clone()
                };
                let msk_t = ep_mask.clone().slice([start..end, 0..ACTION_SPACE_SIZE]);
                let act_t = ep_act.clone().slice([start..end, 0..1]);
                let tgt_t = ep_targets.clone().slice([start..end, 0..9]);
                let hl_t = ep_hl.clone().slice([start..end, 0..HL_NUM_BINS]);
                let aux_ko_tgt = ep_aux_ko.clone().slice([start..end, 0..2]);
                let aux_surv_tgt = ep_aux_surv.clone().slice([start..end, 0..6]);

                let old_lp_t = tgt_t.clone().slice([0..cur_mb, 0..1]).squeeze_dim::<1>(1);
                let _old_val_t = tgt_t.clone().slice([0..cur_mb, 1..2]).squeeze_dim::<1>(1);
                let adv_t = tgt_t.clone().slice([0..cur_mb, 2..3]).squeeze_dim::<1>(1);
                let ret_t = tgt_t.clone().slice([0..cur_mb, 3..4]).squeeze_dim::<1>(1);
                let z_t = tgt_t.clone().slice([0..cur_mb, 4..5]).squeeze_dim::<1>(1);
                let lm_t = tgt_t.clone().slice([0..cur_mb, 5..6]).squeeze_dim::<1>(1);
                let sp_t = tgt_t.clone().slice([0..cur_mb, 6..7]).squeeze_dim::<1>(1);
                let aux_valid_t = tgt_t.clone().slice([0..cur_mb, 7..8]).squeeze_dim::<1>(1);
                let aux_hp_tgt = tgt_t.slice([0..cur_mb, 8..9]).squeeze_dim::<1>(1);

                let t_fwd0 = Instant::now();
                let fwd_model = if use_amp {
                    model.cast_amp_compute(cfg.infer_dtype)
                } else {
                    model.clone()
                };
                let fwd_out = fwd_model.forward_all(obs_t, tok_t, eq_t, priv_raw, msk_t.clone());
                let log_probs = fwd_out.log_probs;
                if profile {
                    let _ = log_probs.clone().slice([0..1, 0..1]).into_scalar::<f32>();
                }
                prof_fwd_ms += t_fwd0.elapsed().as_secs_f64() * 1000.0;

                let t_loss0 = Instant::now();
                let new_lp = log_probs.clone().gather(1, act_t).squeeze_dim::<1>(1);
                let log_ratio = (new_lp - old_lp_t) * lm_t.clone();
                let ratio = log_ratio.clone().exp();
                let surr1 = ratio.clone() * adv_t.clone();
                let surr2 = ratio
                    .clone()
                    .clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    * adv_t;
                let lm_denom = lm_t.clone().sum().clamp_min(1.0);
                let pg_loss = -(surr1.min_pair(surr2) * lm_t.clone())
                    .sum()
                    .div(lm_denom.clone());

                // 1. HL-Gauss 31-bin distributional `V_oracle` CE + `oracle_win_logit` BCE
                let v_log_probs = log_softmax(fwd_out.v_oracle_logits.clone(), 1);
                let hl_ce_row = -(hl_t * v_log_probs).sum_dim(1).squeeze_dim::<1>(1);
                let v_oracle_hl_loss = (hl_ce_row * lm_t.clone()).sum().div(lm_denom.clone());

                let oracle_win_bce_row = bce_with_logits_elementwise(
                    fwd_out.oracle_win_logit.clone().unsqueeze_dim::<2>(1),
                    z_t.clone().unsqueeze_dim::<2>(1),
                )
                .squeeze_dim::<1>(1);
                let oracle_win_loss = (oracle_win_bce_row * lm_t.clone())
                    .sum()
                    .div(lm_denom.clone());

                // 2. Decoupled Public Win-Probability Head (`p_win_logit`):
                //    50% exact outcome `z_t` + 50% `sg(sigmoid(oracle_win_logit))`
                let oracle_win_prob_det = sigmoid(fwd_out.oracle_win_logit.detach());
                let p_win_tgt = z_t.mul_scalar(0.5) + oracle_win_prob_det.mul_scalar(0.5);
                let p_win_bce_row = bce_with_logits_elementwise(
                    fwd_out.p_win_logit.clone().unsqueeze_dim::<2>(1),
                    p_win_tgt.unsqueeze_dim::<2>(1),
                )
                .squeeze_dim::<1>(1);
                let v_pub_loss = (p_win_bce_row * lm_t.clone()).sum().div(lm_denom.clone());

                // 3. KataGo End-of-Round (EOR) auxiliary losses (masked by `lm_t * aux_valid_t`)
                let aux_mask = lm_t.clone() * aux_valid_t;
                let aux_denom = aux_mask.clone().sum().clamp_min(1.0);
                let eor_hp_loss = (huber_elementwise(fwd_out.aux_eor_hp - aux_hp_tgt, 1.0)
                    * aux_mask.clone())
                .sum()
                .div(aux_denom.clone());
                let eor_surv_row = bce_with_logits_elementwise(fwd_out.aux_char_surv, aux_surv_tgt)
                    .mean_dim(1)
                    .squeeze_dim::<1>(1);
                let eor_surv_loss = (eor_surv_row * aux_mask.clone())
                    .sum()
                    .div(aux_denom.clone());
                let eor_ko_row = bce_with_logits_elementwise(fwd_out.aux_eor_ko, aux_ko_tgt)
                    .mean_dim(1)
                    .squeeze_dim::<1>(1);
                let eor_ko_loss = (eor_ko_row * aux_mask).sum().div(aux_denom);
                let aux_total_loss = eor_hp_loss.mul_scalar(AUX_EOR_HP_COEF)
                    + eor_surv_loss.mul_scalar(AUX_EOR_SURV_COEF)
                    + eor_ko_loss.mul_scalar(AUX_EOR_KO_COEF);

                // 4. Permutation-Invariant Belief Head loss (zero-slice, strictly `lm_t`-masked):
                //    [0..8] dice Huber (w=1/8) + [8..32] opp hand/pile bag Huber (w=1/24) + [32..64] threat-bucket BCE
                let belief_pred = fwd_out.belief_pred;
                let h_32 = huber_elementwise(
                    belief_pred.clone().slice([0..cur_mb, 0..32])
                        - priv_t.clone().slice([0..cur_mb, 0..32]),
                    1.0,
                );
                let dice_bag_row = (h_32 * belief_col_w.clone()).sum_dim(1).squeeze_dim::<1>(1);

                let b_buckets = belief_pred.slice([0..cur_mb, 32..PRIVILEGED_DIM]);
                let p_buckets = priv_t.slice([0..cur_mb, 32..PRIVILEGED_DIM]);
                let bucket_row = bce_with_logits_elementwise(b_buckets, p_buckets)
                    .mean_dim(1)
                    .squeeze_dim::<1>(1);

                let belief_loss = ((dice_bag_row + bucket_row) * lm_t.clone())
                    .sum()
                    .div(lm_denom.clone());

                // 5. Entropy bonus + FP32 shift-invariant legal-logit variance z-loss
                let illegal_bool = msk_t.clone().lower_elem(0.5);
                let safe_lp = log_probs.mask_fill(illegal_bool, 0.0f32);
                let probs = safe_lp.clone().exp() * msk_t.clone();
                let ent_per_state = -(probs.clone() * safe_lp.clone())
                    .sum_dim(1)
                    .squeeze_dim::<1>(1);
                let entropy = (ent_per_state * lm_t.clone()).sum().div(lm_denom.clone());

                let n_legal = msk_t.clone().sum_dim(1).clamp_min(1.0);
                let mean_legal_lp = safe_lp.clone().sum_dim(1).div(n_legal.clone());
                let centered_lp = (safe_lp.clone() - mean_legal_lp) * msk_t;
                let z_loss_per_state = (centered_lp.clone() * centered_lp)
                    .sum_dim(1)
                    .div(n_legal)
                    .squeeze_dim::<1>(1);
                let z_loss = (z_loss_per_state * lm_t.clone())
                    .sum()
                    .div(lm_denom.clone());

                let v_oracle_loss = v_oracle_hl_loss + oracle_win_loss.mul_scalar(0.5);
                let mut loss = pg_loss.clone()
                    + (v_oracle_loss.clone() + v_pub_loss.clone()).mul_scalar(cfg.vf_coef)
                    + belief_loss.clone().mul_scalar(cfg.belief_coef)
                    + aux_total_loss.clone()
                    - entropy.clone().mul_scalar(cur_ent_coef)
                    + z_loss.mul_scalar(Z_LOSS_COEF);

                // 5. Exact Single-Counted R-NaD step-t KL penalty (self-play only: masked by `sp_t`;
                //    divided by `lm_denom` and scaled by `eta / adv_scale` to match `pg_loss` scale!)
                let mut rnad_kl_det: Option<Tensor<1>> = None;
                if let Some(ref reg_lp_ep) = ep_reg_lp {
                    let mut reg_lp_t = reg_lp_ep.clone().slice([start..end, 0..ACTION_SPACE_SIZE]);
                    if reg_lp_t.dtype() != DType::F32 {
                        reg_lp_t = reg_lp_t.cast(FloatDType::F32);
                    }
                    let kl_per_state = (probs * (safe_lp - reg_lp_t))
                        .sum_dim(1)
                        .squeeze_dim::<1>(1);
                    let kl_loss = (kl_per_state * sp_t).sum().div(lm_denom.clone());
                    if should_log {
                        rnad_kl_det = Some(kl_loss.clone().detach());
                    }
                    loss = loss + kl_loss.mul_scalar(lambda_kl);
                }

                // Track approx_kl on GPU for epoch early-stopping (no mid-epoch sync)
                let need_akl = epoch + 1 < cfg.ppo_epochs || should_log;
                let akl_mb = need_akl.then(|| {
                    (((ratio.clone() - 1.0) - log_ratio) * lm_t.clone())
                        .sum()
                        .div(lm_denom.clone())
                        .detach()
                });
                if epoch + 1 < cfg.ppo_epochs
                    && let Some(ref kl_mb) = akl_mb
                {
                    approx_kl_acc = Some(match approx_kl_acc {
                        Some(acc) => acc + kl_mb.clone(),
                        None => kl_mb.clone(),
                    });
                    ep_mbs += 1;
                }

                if should_log {
                    let add_acc = |slot: &mut Option<Tensor<1>>, val: Tensor<1>| {
                        let d = val.detach();
                        *slot = Some(match slot.take() {
                            Some(acc) => acc + d,
                            None => d,
                        });
                    };
                    let ret_det = ret_t.detach();
                    let lm_det = lm_t.clone().detach();
                    let lm_den_det = lm_denom.clone().detach();
                    let ret_mean = (ret_det.clone() * lm_det.clone())
                        .sum()
                        .div(lm_den_det.clone());
                    let ret_centered = ret_det.clone() - ret_mean;
                    let ret_var = (ret_centered.clone() * ret_centered * lm_det.clone())
                        .sum()
                        .div(lm_den_det.clone())
                        .clamp_min(1e-6);
                    let v_oracle = (softmax(fwd_out.v_oracle_logits.detach(), 1)
                        * hl_bin_centers.clone())
                    .sum_dim(1)
                    .squeeze_dim::<1>(1);
                    let v_pub = sigmoid(fwd_out.p_win_logit.detach())
                        .mul_scalar(2.0)
                        .sub_scalar(1.0);
                    let vo_err = v_oracle - ret_det.clone();
                    let vo_err_mean = (vo_err.clone() * lm_det.clone())
                        .sum()
                        .div(lm_den_det.clone());
                    let vo_err_c = vo_err - vo_err_mean;
                    let vo_res_var = (vo_err_c.clone() * vo_err_c * lm_det.clone())
                        .sum()
                        .div(lm_den_det.clone());
                    let vo_ev = vo_res_var
                        .div(ret_var.clone())
                        .neg()
                        .add_scalar(1.0f32)
                        .clamp(-5.0, 1.0);
                    let vp_err = v_pub - ret_det;
                    let vp_err_mean = (vp_err.clone() * lm_det.clone())
                        .sum()
                        .div(lm_den_det.clone());
                    let vp_err_c = vp_err - vp_err_mean;
                    let vp_res_var = (vp_err_c.clone() * vp_err_c * lm_det).sum().div(lm_den_det);
                    let vp_ev = vp_res_var
                        .div(ret_var)
                        .neg()
                        .add_scalar(1.0f32)
                        .clamp(-5.0, 1.0);
                    let clip_mb = ((ratio - 1.0).abs().greater_elem(cfg.clip_coef).float() * lm_t)
                        .sum()
                        .div(lm_denom);
                    add_acc(&mut loss_acc_t, loss.clone());
                    add_acc(&mut pg_acc_t, pg_loss);
                    add_acc(&mut vo_acc_t, v_oracle_loss);
                    add_acc(&mut vp_acc_t, v_pub_loss);
                    add_acc(&mut bel_acc_t, belief_loss);
                    add_acc(&mut aux_acc_t, aux_total_loss);
                    add_acc(&mut ent_acc_t, entropy);
                    if let Some(kl_mb) = akl_mb {
                        add_acc(&mut akl_acc_t, kl_mb);
                    }
                    add_acc(&mut clip_acc_t, clip_mb);
                    if let Some(rkl) = rnad_kl_det {
                        add_acc(&mut rkl_acc_t, rkl);
                    }
                    add_acc(&mut vo_ev_acc_t, vo_ev);
                    add_acc(&mut vp_ev_acc_t, vp_ev);
                    mb_count += 1;
                }
                if profile {
                    let _ = loss.clone().into_scalar::<f32>();
                }
                prof_loss_ms += t_loss0.elapsed().as_secs_f64() * 1000.0;

                let t_bwd0 = Instant::now();
                let grads = if amp_loss_scale != 1.0 {
                    loss.mul_scalar(amp_loss_scale).backward()
                } else {
                    loss.backward()
                };
                let mut grads = GradientsParams::from_grads(grads, &model);
                if profile {
                    sync_first_grad(&model, &grads);
                }
                prof_bwd_ms += t_bwd0.elapsed().as_secs_f64() * 1000.0;

                let t_clip0 = Instant::now();
                let grad_norm_t = clip_global_grad_norm_unscaled(
                    &model,
                    &mut grads,
                    GLOBAL_GRAD_CLIP_NORM,
                    1.0 / amp_loss_scale,
                );
                if should_log && let Some(gn) = grad_norm_t {
                    gnorm_acc_t = Some(match gnorm_acc_t.take() {
                        Some(acc) => acc + gn,
                        None => gn,
                    });
                }
                if profile {
                    sync_first_grad(&model, &grads);
                }
                prof_clip_ms += t_clip0.elapsed().as_secs_f64() * 1000.0;

                let t_adam0 = Instant::now();
                model = optim.step(cur_lr, model, grads);
                reg_matches_infer = false;
                if profile {
                    sync_first_param(&model);
                }
                prof_adamw_ms += t_adam0.elapsed().as_secs_f64() * 1000.0;
                start = end;
            }

            if let Some(kl_t) = approx_kl_acc {
                let mean_kl = kl_t.into_scalar::<f32>() / (ep_mbs.max(1) as f32);
                if mean_kl > PPO_TARGET_KL {
                    break;
                }
            }
        }
        let opt_ms = opt_t0.elapsed().as_secs_f64() * 1000.0;
        if profile {
            println!(
                "  [PROFILE upd={update:05}] roll(cpu_env={prof_cpu_env_ms:.1}ms gpu_inf_d2h={prof_gpu_infer_ms:.1}ms) | opt(cat={prof_cat_ms:.1}ms rnad={prof_rnad_ms:.1}ms boot={prof_boot_ms:.1}ms gae={prof_gae_ms:.1}ms perm={prof_perm_ms:.1}ms fwd={prof_fwd_ms:.1}ms loss={prof_loss_ms:.1}ms bwd={prof_bwd_ms:.1}ms clip={prof_clip_ms:.1}ms adamw={prof_adamw_ms:.1}ms)"
            );
        }

        if let Some(ref mut ema) = ema_model {
            let src_f32 = model.valid().to_device(infer_device);
            ema.update_ema_from(&src_f32, cfg.ema_decay);
        }

        if cfg.pfsp_pool_size > 0
            && cfg.pfsp_snapshot_every > 0
            && update.is_multiple_of(cfg.pfsp_snapshot_every)
        {
            pool.push_snapshot(
                make_infer_net(&model),
                global_steps,
                total_target_steps,
                &mut rng,
            );
        }

        if should_log {
            let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
            let sps = ((local_upd * batch_total) as f64) / elapsed;
            let inv_mb = 1.0 / (mb_count.max(1) as f32);
            let stats_vec: Vec<f32> = if let Some(l_acc) = loss_acc_t {
                let z = Tensor::<1>::zeros([1], &train_device);
                let packed = Tensor::cat(
                    vec![
                        l_acc,
                        pg_acc_t.unwrap_or_else(|| z.clone()),
                        vo_acc_t.unwrap_or_else(|| z.clone()),
                        vp_acc_t.unwrap_or_else(|| z.clone()),
                        bel_acc_t.unwrap_or_else(|| z.clone()),
                        aux_acc_t.unwrap_or_else(|| z.clone()),
                        ent_acc_t.unwrap_or_else(|| z.clone()),
                        akl_acc_t.unwrap_or_else(|| z.clone()),
                        clip_acc_t.unwrap_or_else(|| z.clone()),
                        rkl_acc_t.unwrap_or_else(|| z.clone()),
                        vo_ev_acc_t.unwrap_or_else(|| z.clone()),
                        vp_ev_acc_t.unwrap_or_else(|| z.clone()),
                        gnorm_acc_t.unwrap_or(z),
                    ],
                    0,
                );
                packed.into_data().try_to_vec().unwrap_or_default()
            } else {
                Vec::new()
            };
            let g = |i: usize| stats_vec.get(i).copied().unwrap_or(0.0) * inv_mb;
            let (
                avg_loss,
                avg_pg,
                avg_vo,
                avg_vp,
                avg_bel,
                avg_aux,
                avg_ent,
                avg_akl,
                avg_clip,
                avg_rkl,
                avg_vo_ev,
                avg_vp_ev,
                avg_gnorm,
            ) = (
                g(0),
                g(1),
                g(2),
                g(3),
                g(4),
                g(5),
                g(6),
                g(7),
                g(8),
                g(9),
                g(10),
                g(11),
                g(12),
            );
            let avg_ep_len = if games_done > 0 {
                (batch_total as f32) / (games_done as f32)
            } else {
                0.0
            };
            let avg_rounds = if games_done > 0 {
                (rounds_sum as f32) / (games_done as f32)
            } else {
                0.0
            };
            let focus_games = focus_games_first + focus_games_second;
            let focus_wr = (focus_games > 0)
                .then_some((focus_wins_first + focus_wins_second) as f32 / (focus_games as f32));
            let focus_first_wr = (focus_games_first > 0)
                .then_some(focus_wins_first as f32 / (focus_games_first as f32));
            let focus_second_wr = (focus_games_second > 0)
                .then_some(focus_wins_second as f32 / (focus_games_second as f32));
            let (pfsp_a_wr, pfsp_r_wr, pfsp_n_wr) = pool.tier_win_rates();
            let fin_opt = |x: f32| x.is_finite().then_some(x);
            let focus_suffix = match (focus_wr, focus_first_wr, focus_second_wr) {
                (Some(fw), f1, f2) => format!(
                    " fwr={:.0}%({}/{})",
                    fw * 100.0,
                    f1.map_or("-".to_string(), |v| format!("{:.0}%", v * 100.0)),
                    f2.map_or("-".to_string(), |v| format!("{:.0}%", v * 100.0)),
                ),
                _ => String::new(),
            };
            let pm = pool.meta();
            println!(
                "upd={update:05} | steps={global_steps:9} | sps={sps:7.0} | roll={roll_ms:5.0}ms opt={opt_ms:5.0}ms | games={games_done:4} len={avg_ep_len:4.1} rnd={avg_rounds:3.1} | pool={} (a{} r{} n{}) | lr={cur_lr:.2e} | loss={avg_loss:.4} (pg={avg_pg:+.4} vo={avg_vo:.4} vp={avg_vp:.4} bel={avg_bel:.4} aux={avg_aux:.4} ent={avg_ent:.3} akl={avg_akl:.4} clip={avg_clip:.3} rkl={avg_rkl:.4} gn={avg_gnorm:.2} ev={avg_vp_ev:.2}/{avg_vo_ev:.2} brier={pwin_brier:.3}){focus_suffix}",
                pool.len(),
                pm.num_anchors,
                pm.num_reservoir,
                pm.num_recent,
            );
            write_metric(&serde_json::json!({
                "type": "train",
                "update": update,
                "steps": global_steps,
                "sps": sps,
                "roll_ms": roll_ms,
                "opt_ms": opt_ms,
                "games": games_done,
                "avg_ep_len": avg_ep_len,
                "avg_rounds": avg_rounds,
                "pool": pool.len(),
                "anchors": pm.num_anchors,
                "reservoir": pm.num_reservoir,
                "recent": pm.num_recent,
                "lr": cur_lr,
                "loss": avg_loss,
                "pg_loss": avg_pg,
                "v_oracle_loss": avg_vo,
                "v_pub_loss": avg_vp,
                "belief_loss": avg_bel,
                "aux_eor_loss": avg_aux,
                "entropy": avg_ent,
                "approx_kl": avg_akl,
                "clip_frac": avg_clip,
                "rnad_kl": avg_rkl,
                "grad_norm": fin_opt(avg_gnorm),
                "v_oracle_ev": fin_opt(avg_vo_ev),
                "v_pub_ev": fin_opt(avg_vp_ev),
                "pwin_brier": fin_opt(pwin_brier),
                "focus_games": focus_games,
                "focus_wr": focus_wr,
                "focus_first_wr": focus_first_wr,
                "focus_second_wr": focus_second_wr,
                "pfsp_anchors_wr": pfsp_a_wr,
                "pfsp_reservoir_wr": pfsp_r_wr,
                "pfsp_recent_wr": pfsp_n_wr,
            }));
        }

        if cfg.eval_every > 0 && update.is_multiple_of(cfg.eval_every) {
            let eval_net_owned;
            let eval_net = if let Some(ref ema) = ema_model {
                ema
            } else {
                eval_net_owned = model.valid().to_device(infer_device);
                &eval_net_owned
            };
            let gen_rep =
                evaluate_generalization_suite(eval_net, infer_device, &deck_pool, 16, false, 0);
            let wr_srch = evaluate_net_with_pool(eval_net, infer_device, true, 16, 2, &deck_pool);
            let focus_srch = focus_pool.as_ref().map(|fp| {
                evaluate_focus_vs_pool(eval_net, infer_device, true, 16, 2, fp, &deck_pool)
            });
            let mut focus_arch_map = serde_json::Map::new();
            let mut focus_arch_str = String::new();
            if let Some(ref fp) = focus_pool {
                for (tag, sub_pool) in &focus_archetype_pools {
                    let wr =
                        evaluate_focus_vs_pool(eval_net, infer_device, true, 8, 2, fp, sub_pool);
                    focus_arch_map.insert((*tag).to_string(), serde_json::json!(wr));
                    if !focus_arch_str.is_empty() {
                        focus_arch_str.push(' ');
                    }
                    focus_arch_str.push_str(&format!("{tag}={:.0}%", wr * 100.0));
                }
            }
            if let Some(fwr) = focus_srch {
                let arch_part = if focus_arch_str.is_empty() {
                    String::new()
                } else {
                    format!(" [{focus_arch_str}]")
                };
                println!(
                    "  >>> [Burn Eval @ upd={update}] vs Random (meta={:.1}% | mut={:.1}% | unseen={:.1}%) | vs Search(d=2): {:.1}% | Focus 1vN vs Search(d=2): {:.1}%{arch_part}",
                    gen_rep.meta_wr * 100.0,
                    gen_rep.mutated_meta_wr * 100.0,
                    gen_rep.unseen_synergy_wr * 100.0,
                    wr_srch * 100.0,
                    fwr * 100.0
                );
            } else {
                println!(
                    "  >>> [Burn Eval @ upd={update}] vs Random (meta={:.1}% | mut={:.1}% | unseen={:.1}%) | vs Search(d=2): {:.1}%",
                    gen_rep.meta_wr * 100.0,
                    gen_rep.mutated_meta_wr * 100.0,
                    gen_rep.unseen_synergy_wr * 100.0,
                    wr_srch * 100.0
                );
            }
            write_metric(&serde_json::json!({
                "type": "eval",
                "update": update,
                "steps": global_steps,
                "meta_wr": gen_rep.meta_wr,
                "mutated_meta_wr": gen_rep.mutated_meta_wr,
                "unseen_synergy_wr": gen_rep.unseen_synergy_wr,
                "vs_search_d2_wr": wr_srch,
                "focus_vs_search_d2_wr": focus_srch,
                "focus_archetype_wr": serde_json::Value::Object(focus_arch_map),
            }));
        }

        if cfg.save_every > 0 && update.is_multiple_of(cfg.save_every) {
            save_full_training_checkpoint(
                &model.valid().to_device(infer_device),
                ema_model.as_ref(),
                &reg_net_infer,
                &optim,
                cfg,
                &deck_pool,
                &pool,
                update,
                global_steps,
                ema_adv_std,
            );
        }

        if stop_requested.load(Ordering::Relaxed) {
            println!(
                "[Retaim SOTA-v5.0 Burn-RL] Termination signal received at update {update}; saving checkpoint and exiting cleanly."
            );
            break;
        }
    }

    save_full_training_checkpoint(
        &model.valid().to_device(infer_device),
        ema_model.as_ref(),
        &reg_net_infer,
        &optim,
        cfg,
        &deck_pool,
        &pool,
        last_update,
        global_steps,
        ema_adv_std,
    );
    println!(
        "[Retaim SOTA-v5.0 Burn-RL] Saved final checkpoint to {} (+ .ema.bpk, .optim.mpk, .rnad.mpk, .pfsp/, .state.json, .meta.json, .metrics.jsonl)",
        cfg.save_path
    );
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

    #[test]
    fn f32_to_bf16_bits_rne_edge_cases() {
        use crate::vec_env::f32_to_bf16_bits;

        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xC000);
        // Tie-to-even: LSB=0 stays 0x3F80; LSB=1 rounds up to 0x3F82
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Above midpoint rounds up regardless of LSB
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8001)), 0x3F81);
        // Infinities and overflow to infinity
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7F80);
        // NaN preserves NaN exponent and sets quiet bit
        let qnan = f32_to_bf16_bits(f32::from_bits(0x7F80_0001));
        assert_eq!(qnan & 0x7F80, 0x7F80);
        assert_ne!(qnan & 0x007F, 0);
    }

    #[test]
    fn pfsp_pool_ema_update_and_disk_persistence_roundtrip() {
        let device = Device::default();
        let net_cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let net = net_cfg.init(&device);
        let mut rng = MinStdRng::new(42);
        let dir = std::env::temp_dir().join(format!("retaim_pfsp_persist_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stem = dir.join("ckpt");
        let stem_str = stem.to_str().unwrap();

        let mut pool = StratifiedPfspPool::new(8);
        // Smoke fallback puts first snapshot in anchor tier
        pool.push_snapshot(net.clone(), 1024, 10_000, &mut rng);
        // Second snapshot goes into recent tier
        pool.push_snapshot(net.clone(), 2048, 10_000, &mut rng);
        assert_eq!(pool.anchors.len(), 1);
        assert_eq!(pool.recent.len(), 1);

        // Record focus & general wins and verify EMA moves smoothly from 0.5
        pool.get_mut(0).record_batch(10.0, 10.0, 8.0, 8.0, 2.0, 2.0);
        assert!(pool.get(0).ema_wr > 0.5 && pool.get(0).ema_wr < 1.0);
        assert!(pool.get(0).ema_focus_wr > 0.5);
        assert!(pool.get(0).ema_general_wr > 0.5);
        let saved_wr = pool.get(0).ema_wr;
        let saved_games = pool.get(0).games;

        // Place a stale file in `.pfsp/` and verify save prunes it
        let pfsp_dir = Path::new(&format!("{stem_str}.pfsp")).to_path_buf();
        std::fs::create_dir_all(&pfsp_dir).unwrap();
        let stale = pfsp_dir.join("999.bpk");
        std::fs::write(&stale, b"stale").unwrap();

        let json_state = pool.save_to_dir(stem_str);
        assert!(!stale.exists(), "evicted/stale .bpk must be pruned");
        assert!(pfsp_dir.join("1.bpk").exists());
        assert!(pfsp_dir.join("2.bpk").exists());

        let mut reloaded = StratifiedPfspPool::new(8);
        let count =
            reloaded.load_from_state(stem_str, &json_state, &net_cfg, &device, FloatDType::F32);
        assert_eq!(count, 2);
        assert_eq!(reloaded.anchors.len(), 1);
        assert_eq!(reloaded.recent.len(), 1);
        assert!((reloaded.get(0).ema_wr - saved_wr).abs() < 1e-6);
        assert!((reloaded.get(0).games - saved_games).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bf16_step_batch_packing_and_rnad_adv_scale_resume_smoke() {
        let mut env = RustBatchEnv::new(4, 99, 0.01);
        env.set_mutate_ratio(0.5);
        let mut out = StepBatchOut::new_with_bf16(4, true);
        env.reset_all_into(&mut out);
        assert!(out.has_bf16());
        assert_eq!(out.actor_obs_bf16.len(), 4 * ACTOR_OBS_DIM * 2);
        assert_eq!(out.critic_priv_bf16.len(), 4 * PRIVILEGED_DIM * 2);

        // Verify BF16 roundtrip matches original f32 within BF16 mantissa precision
        for (i, &orig) in out.actor_obs.iter().take(64).enumerate() {
            let bits =
                u16::from_le_bytes([out.actor_obs_bf16[i * 2], out.actor_obs_bf16[i * 2 + 1]]);
            let decoded = f32::from_bits((bits as u32) << 16);
            assert!(
                (decoded - orig).abs() <= orig.abs() * 0.01 + 1e-6,
                "bf16 pack mismatch at {i}: {orig} vs {decoded}"
            );
        }

        // Verify training + resume persists ema_adv_std and PFSP snapshots
        let device = Device::default();
        let dir = std::env::temp_dir().join(format!("retaim_wave1_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stem = dir.join("run");
        let stem_str = stem.to_str().unwrap();

        let cfg = PpoConfig {
            num_envs: 4,
            rollout_steps: 4,
            total_updates: 2,
            minibatch_size: 8,
            ppo_epochs: 1,
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            pfsp_pool_size: 4,
            pfsp_snapshot_every: 1,
            mutate_ratio: 0.25,
            log_every: 1,
            eval_every: 0,
            save_every: 0,
            save_path: stem_str.to_string(),
            ..PpoConfig::default()
        };
        run_ppo_training(&cfg, &device);
        let state_raw = std::fs::read_to_string(format!("{stem_str}.state.json")).unwrap();
        let state_val: serde_json::Value = serde_json::from_str(&state_raw).unwrap();
        assert!(
            state_val["ema_adv_std"]
                .as_f64()
                .is_some_and(|v| v.is_finite() && v > 0.0)
        );
        assert!(Path::new(&format!("{stem_str}.pfsp")).is_dir());

        let resume_cfg = PpoConfig {
            resume_path: Some(format!("{stem_str}.bpk")),
            total_updates: 1,
            ..cfg
        };
        run_ppo_training(&resume_cfg, &device);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
