// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v2 Pure-Rust Self-Play R-NaD + PPO + Win-Rate-Weighted PFSP League trainer on Burn 0.22.
// Features:
// - DeepNash R-NaD (Regularized Nash Dynamics) masked KL regularization against reference policy
// - AlphaStar win-rate-weighted PFSP opponent pool focusing compute on hardest historical opponents
// - Zero-sum sign-aware GAE + clipped value loss + auxiliary belief distillation
// - Cosine annealing LR schedule + zero-allocation-per-step rollout & minibatch buffers.

use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM};
use retaim_core::rng::MinStdRng;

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
    pub seed: u32,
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
            seed: 42,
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

fn sample_categorical(
    log_probs_row: &[f32],
    mask_row: &[f32],
    rng: &mut MinStdRng,
) -> (usize, f32) {
    let mut max_lp = f32::NEG_INFINITY;
    for (&lp, &m) in log_probs_row.iter().zip(mask_row.iter()) {
        if m > 0.5 && lp > max_lp {
            max_lp = lp;
        }
    }
    let mut probs = [0.0f32; ACTION_SPACE_SIZE];
    let mut sum = 0.0f32;
    for i in 0..ACTION_SPACE_SIZE {
        if mask_row[i] > 0.5 {
            let p = (log_probs_row[i] - max_lp).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if sum <= 0.0 {
        for (i, &m) in mask_row.iter().enumerate() {
            if m > 0.5 {
                return (i, 0.0);
            }
        }
        return (57, 0.0);
    }
    let u = (rng.next_u32() as f32 / 2_147_483_647.0) * sum;
    let mut acc = 0.0f32;
    let mut chosen = 57usize;
    for (i, (&m, &p)) in mask_row.iter().zip(probs.iter()).enumerate() {
        if m > 0.5 {
            acc += p;
            chosen = i;
            if acc >= u {
                break;
            }
        }
    }
    (chosen, log_probs_row[chosen])
}

pub fn argmax_masked(log_probs_row: &[f32], mask_row: &[f32]) -> usize {
    let mut best_i = 57usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, (&lp, &m)) in log_probs_row.iter().zip(mask_row.iter()).enumerate() {
        if m > 0.5 && lp > best_v {
            best_v = lp;
            best_i = i;
        }
    }
    best_i
}

/// Evaluate an inference `RetaimNet` against random or Rust Alpha-Beta search.
pub fn evaluate_net(
    net: &RetaimNet,
    infer_device: &Device,
    vs_search: bool,
    num_games: usize,
    search_depth: u8,
) -> f32 {
    let mut env = RustBatchEnv::new(num_games, if vs_search { 99991 } else { 77773 }, 0.0);
    let mut step_out = StepBatchOut::new(num_games);
    env.reset_all_into(&mut step_out);
    let mut finished = vec![false; num_games];
    let mut chosen = vec![57usize; num_games];
    let mut wins = 0usize;
    let mut rng = MinStdRng::new(12345);

    for _ in 0..1200 {
        if finished.iter().all(|&f| f) {
            break;
        }
        let obs_t = Tensor::<1>::from_data(step_out.actor_obs.as_slice(), infer_device)
            .reshape([num_games, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(step_out.token_ids.as_slice(), infer_device)
            .reshape([num_games, NUM_ENTITY_TOKENS]);
        let msk_t = Tensor::<1>::from_data(step_out.action_mask_f32.as_slice(), infer_device)
            .reshape([num_games, ACTION_SPACE_SIZE]);
        let (lp_t, _) = net.forward_policy(obs_t, tok_t, msk_t);
        let lp_vec: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();

        let opp_acts = if vs_search {
            env.search_actions_batch(search_depth)
        } else {
            (0..num_games)
                .map(|i| {
                    let mrow = &step_out.action_mask_f32
                        [i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    let valid: Vec<usize> = mrow
                        .iter()
                        .enumerate()
                        .filter_map(|(a, &m)| (m > 0.5).then_some(a))
                        .collect();
                    if valid.is_empty() {
                        57
                    } else {
                        valid[rng.next_bound(valid.len())]
                    }
                })
                .collect()
        };

        for i in 0..num_games {
            let model_seat = (i % 2) as u8;
            if step_out.next_actors[i] == model_seat {
                let lrow = &lp_vec[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                let mrow =
                    &step_out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                chosen[i] = argmax_masked(lrow, mrow);
            } else {
                chosen[i] = opp_acts[i];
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

    let total_done = finished.iter().filter(|&&f| f).count().max(1);
    (wins as f32) / (total_done as f32)
}

pub fn save_checkpoint(net: &RetaimNet, path: &str) {
    if let Some(parent) = Path::new(path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    net.clone()
        .save_file(path)
        .expect("failed to save Burn checkpoint");
}

pub fn load_checkpoint(cfg: &RetaimNetConfig, path: &str, device: &Device) -> RetaimNet {
    cfg.init(device).load_file(path)
}

pub fn run_ppo_training(cfg: &PpoConfig, infer_device: &Device) {
    let train_device = Device::autodiff(infer_device.clone());
    let net_cfg = RetaimNetConfig::new()
        .with_d_model(cfg.d_model)
        .with_n_heads(cfg.n_heads)
        .with_n_layers(cfg.n_layers);

    let mut model = net_cfg.init(&train_device);
    // DeepNash R-NaD reference policy `pi_reg` (frozen on inference device, synced periodically)
    let mut reg_net = model.valid().to_device(infer_device);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
        .init();

    let mut env = RustBatchEnv::new(cfg.num_envs, cfg.seed, cfg.hp_shaping);
    let mut step_out = StepBatchOut::new(cfg.num_envs);
    env.reset_all_into(&mut step_out);
    let mut step_acts = vec![57usize; cfg.num_envs];
    let mut rng = MinStdRng::new(cfg.seed.wrapping_mul(997) + 17);

    let mut pool: VecDeque<PfspEntry> = VecDeque::with_capacity(cfg.pfsp_pool_size);
    let pfsp_envs = cfg.num_envs / 4;

    let n = cfg.num_envs;
    let t_steps = cfg.rollout_steps;
    let batch_total = n * t_steps;
    let use_rnad = cfg.rnad_eta > 0.0;

    let mut obs_buf = vec![0.0f32; batch_total * ACTOR_OBS_DIM];
    let mut tok_buf = vec![0i32; batch_total * NUM_ENTITY_TOKENS];
    let mut priv_buf = vec![0.0f32; batch_total * PRIVILEGED_DIM];
    let mut mask_buf = vec![0.0f32; batch_total * ACTION_SPACE_SIZE];
    let mut reg_lp_buf = if use_rnad {
        vec![0.0f32; batch_total * ACTION_SPACE_SIZE]
    } else {
        Vec::new()
    };
    let mut act_buf = vec![0i32; batch_total];
    let mut logp_buf = vec![0.0f32; batch_total];
    let mut val_buf = vec![0.0f32; batch_total];
    let mut rew_buf = vec![0.0f32; batch_total];
    let mut done_buf = vec![false; batch_total];
    let mut actor_id_buf = vec![0u8; batch_total];

    // Pre-allocated minibatch buffers (reused across all epochs & updates)
    let max_mb = cfg.minibatch_size.min(batch_total);
    let mut mb_obs = Vec::with_capacity(max_mb * ACTOR_OBS_DIM);
    let mut mb_tok = Vec::with_capacity(max_mb * NUM_ENTITY_TOKENS);
    let mut mb_priv = Vec::with_capacity(max_mb * PRIVILEGED_DIM);
    let mut mb_mask = Vec::with_capacity(max_mb * ACTION_SPACE_SIZE);
    let mut mb_reg_lp = Vec::with_capacity(if use_rnad {
        max_mb * ACTION_SPACE_SIZE
    } else {
        0
    });
    let mut mb_act = Vec::with_capacity(max_mb);
    let mut mb_old_lp = Vec::with_capacity(max_mb);
    let mut mb_old_val = Vec::with_capacity(max_mb);
    let mut mb_adv = Vec::with_capacity(max_mb);
    let mut mb_ret = Vec::with_capacity(max_mb);

    let mut advantages = vec![0.0f32; batch_total];
    let mut returns = vec![0.0f32; batch_total];
    let mut last_gae = vec![0.0f32; n];
    let mut perm: Vec<usize> = (0..batch_total).collect();

    let start_time = Instant::now();
    let mut global_steps = 0usize;

    println!(
        "[Retaim SOTA-v2 Burn-RL] R-NaD+PPO+PFSP | device={infer_device:?} | envs={n} | T={t_steps} | d={} L={} | rnad_eta={} | tokens={NUM_ENTITY_TOKENS}",
        cfg.d_model, cfg.n_layers, cfg.rnad_eta,
    );

    for update in 1..=cfg.total_updates {
        // Cosine annealing LR schedule from `lr` down to `0.1 * lr`
        let progress = ((update - 1) as f64) / (cfg.total_updates.max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        let cur_lr = cfg.lr * (0.1 + 0.9 * cosine);

        if use_rnad
            && cfg.rnad_sync_every > 0
            && update > 1
            && (update - 1) % cfg.rnad_sync_every == 0
        {
            reg_net = model.valid().to_device(infer_device);
        }

        let infer_net = model.valid().to_device(infer_device);
        let pfsp_idx = if pfsp_envs > 0 {
            select_pfsp_idx(&pool, &mut rng)
        } else {
            None
        };

        // ---- 1. Pure-Rust Rollout ----
        let mut games_done = 0usize;
        let mut pfsp_self_wins = 0.0f32;
        let mut pfsp_games = 0.0f32;

        for t in 0..t_steps {
            let row_off = t * n;
            obs_buf[row_off * ACTOR_OBS_DIM..(row_off + n) * ACTOR_OBS_DIM]
                .copy_from_slice(&step_out.actor_obs);
            tok_buf[row_off * NUM_ENTITY_TOKENS..(row_off + n) * NUM_ENTITY_TOKENS]
                .copy_from_slice(&step_out.token_ids);
            priv_buf[row_off * PRIVILEGED_DIM..(row_off + n) * PRIVILEGED_DIM]
                .copy_from_slice(&step_out.critic_priv);
            mask_buf[row_off * ACTION_SPACE_SIZE..(row_off + n) * ACTION_SPACE_SIZE]
                .copy_from_slice(&step_out.action_mask_f32);
            actor_id_buf[row_off..row_off + n].copy_from_slice(&step_out.next_actors);

            let obs_t = Tensor::<1>::from_data(step_out.actor_obs.as_slice(), infer_device)
                .reshape([n, ACTOR_OBS_DIM]);
            let tok_t = Tensor::<1, Int>::from_data(step_out.token_ids.as_slice(), infer_device)
                .reshape([n, NUM_ENTITY_TOKENS]);
            let priv_t = Tensor::<1>::from_data(step_out.critic_priv.as_slice(), infer_device)
                .reshape([n, PRIVILEGED_DIM]);
            let msk_t = Tensor::<1>::from_data(step_out.action_mask_f32.as_slice(), infer_device)
                .reshape([n, ACTION_SPACE_SIZE]);

            let (lp_t, val_t, _) =
                infer_net.forward_all(obs_t.clone(), tok_t.clone(), priv_t, msk_t.clone());
            let lp_vec: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();
            let val_vec: Vec<f32> = val_t.into_data().try_to_vec().unwrap();

            if use_rnad {
                let (rlp_t, _) =
                    reg_net.forward_policy(obs_t.clone(), tok_t.clone(), msk_t.clone());
                let rlp_vec: Vec<f32> = rlp_t.into_data().try_to_vec().unwrap();
                reg_lp_buf[row_off * ACTION_SPACE_SIZE..(row_off + n) * ACTION_SPACE_SIZE]
                    .copy_from_slice(&rlp_vec);
            }

            let opp_lp_vec: Option<Vec<f32>> = pfsp_idx.map(|idx| {
                let (olp, _) = pool[idx].net.forward_policy(
                    obs_t.slice([0..pfsp_envs, 0..ACTOR_OBS_DIM]),
                    tok_t.slice([0..pfsp_envs, 0..NUM_ENTITY_TOKENS]),
                    msk_t.slice([0..pfsp_envs, 0..ACTION_SPACE_SIZE]),
                );
                olp.into_data().try_to_vec().unwrap()
            });

            for i in 0..n {
                let mrow =
                    &step_out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                let (a, lp) = if i < pfsp_envs
                    && step_out.next_actors[i] == 1
                    && let Some(ref olp) = opp_lp_vec
                {
                    let lrow = &olp[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    sample_categorical(lrow, mrow, &mut rng)
                } else {
                    let lrow = &lp_vec[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    sample_categorical(lrow, mrow, &mut rng)
                };
                step_acts[i] = a;
                act_buf[row_off + i] = a as i32;
                logp_buf[row_off + i] = lp;
                val_buf[row_off + i] = val_vec[i];
            }

            env.step_batch_into(&step_acts, &mut step_out);
            rew_buf[row_off..row_off + n].copy_from_slice(&step_out.rewards);
            done_buf[row_off..row_off + n].copy_from_slice(&step_out.dones);
            for i in 0..n {
                if step_out.dones[i] {
                    games_done += 1;
                    if i < pfsp_envs && pfsp_idx.is_some() {
                        pfsp_games += 1.0;
                        if step_out.winners[i] == 0 {
                            pfsp_self_wins += 1.0;
                        }
                    }
                }
            }
        }
        if let Some(idx) = pfsp_idx
            && pfsp_games > 0.0
        {
            pool[idx].self_wins += pfsp_self_wins;
            pool[idx].games += pfsp_games;
        }
        global_steps += batch_total;

        // ---- 2. Bootstrap final values + Zero-Sum Sign-Aware GAE ----
        let next_vals: Vec<f32> = {
            let obs_t = Tensor::<1>::from_data(step_out.actor_obs.as_slice(), infer_device)
                .reshape([n, ACTOR_OBS_DIM]);
            let tok_t = Tensor::<1, Int>::from_data(step_out.token_ids.as_slice(), infer_device)
                .reshape([n, NUM_ENTITY_TOKENS]);
            let priv_t = Tensor::<1>::from_data(step_out.critic_priv.as_slice(), infer_device)
                .reshape([n, PRIVILEGED_DIM]);
            let msk_t = Tensor::<1>::from_data(step_out.action_mask_f32.as_slice(), infer_device)
                .reshape([n, ACTION_SPACE_SIZE]);
            let (_, v, _) = infer_net.forward_all(obs_t, tok_t, priv_t, msk_t);
            v.into_data().try_to_vec().unwrap()
        };

        last_gae.fill(0.0);
        for t in (0..t_steps).rev() {
            let row = t * n;
            for i in 0..n {
                let non_term = if done_buf[row + i] { 0.0 } else { 1.0 };
                let (nv, na) = if t == t_steps - 1 {
                    (next_vals[i], step_out.next_actors[i])
                } else {
                    (val_buf[(t + 1) * n + i], actor_id_buf[(t + 1) * n + i])
                };
                let sign = if na == actor_id_buf[row + i] {
                    1.0
                } else {
                    -1.0
                };
                let delta = rew_buf[row + i] + cfg.gamma * non_term * sign * nv - val_buf[row + i];
                last_gae[i] = delta + cfg.gamma * cfg.gae_lambda * non_term * sign * last_gae[i];
                advantages[row + i] = last_gae[i];
                returns[row + i] = last_gae[i] + val_buf[row + i];
            }
        }

        let adv_mean = advantages.iter().sum::<f32>() / (batch_total as f32);
        let adv_var = advantages
            .iter()
            .map(|&a| (a - adv_mean) * (a - adv_mean))
            .sum::<f32>()
            / (batch_total as f32);
        let adv_std = (adv_var + 1e-8).sqrt();
        for a in &mut advantages {
            *a = (*a - adv_mean) / adv_std;
        }

        // ---- 3. Burn 0.22 Autodiff R-NaD + PPO + Belief Update ----
        let mut total_loss_acc = 0.0f32;
        let mut mb_count = 0usize;

        for _ in 0..cfg.ppo_epochs {
            rng.shuffle(&mut perm);
            for chunk in perm.chunks(cfg.minibatch_size) {
                let m = chunk.len();
                mb_obs.clear();
                mb_tok.clear();
                mb_priv.clear();
                mb_mask.clear();
                mb_reg_lp.clear();
                mb_act.clear();
                mb_old_lp.clear();
                mb_old_val.clear();
                mb_adv.clear();
                mb_ret.clear();

                for &idx in chunk {
                    mb_obs.extend_from_slice(
                        &obs_buf[idx * ACTOR_OBS_DIM..(idx + 1) * ACTOR_OBS_DIM],
                    );
                    mb_tok.extend_from_slice(
                        &tok_buf[idx * NUM_ENTITY_TOKENS..(idx + 1) * NUM_ENTITY_TOKENS],
                    );
                    mb_priv.extend_from_slice(
                        &priv_buf[idx * PRIVILEGED_DIM..(idx + 1) * PRIVILEGED_DIM],
                    );
                    mb_mask.extend_from_slice(
                        &mask_buf[idx * ACTION_SPACE_SIZE..(idx + 1) * ACTION_SPACE_SIZE],
                    );
                    if use_rnad {
                        mb_reg_lp.extend_from_slice(
                            &reg_lp_buf[idx * ACTION_SPACE_SIZE..(idx + 1) * ACTION_SPACE_SIZE],
                        );
                    }
                    mb_act.push(act_buf[idx]);
                    mb_old_lp.push(logp_buf[idx]);
                    mb_old_val.push(val_buf[idx]);
                    mb_adv.push(advantages[idx]);
                    mb_ret.push(returns[idx]);
                }

                let obs_t = Tensor::<1>::from_data(mb_obs.as_slice(), &train_device)
                    .reshape([m, ACTOR_OBS_DIM]);
                let tok_t = Tensor::<1, Int>::from_data(mb_tok.as_slice(), &train_device)
                    .reshape([m, NUM_ENTITY_TOKENS]);
                let priv_t = Tensor::<1>::from_data(mb_priv.as_slice(), &train_device)
                    .reshape([m, PRIVILEGED_DIM]);
                let msk_t = Tensor::<1>::from_data(mb_mask.as_slice(), &train_device)
                    .reshape([m, ACTION_SPACE_SIZE]);
                let act_t =
                    Tensor::<1, Int>::from_data(mb_act.as_slice(), &train_device).reshape([m, 1]);
                let old_lp_t = Tensor::<1>::from_data(mb_old_lp.as_slice(), &train_device);
                let old_val_t = Tensor::<1>::from_data(mb_old_val.as_slice(), &train_device);
                let adv_t = Tensor::<1>::from_data(mb_adv.as_slice(), &train_device);
                let ret_t = Tensor::<1>::from_data(mb_ret.as_slice(), &train_device);

                let (log_probs, values, belief_pred) =
                    model.forward_all(obs_t, tok_t, priv_t.clone(), msk_t.clone());

                let new_lp = log_probs.clone().gather(1, act_t).squeeze_dim::<1>(1);
                let ratio = (new_lp - old_lp_t).exp();
                let surr1 = ratio.clone() * adv_t.clone();
                let surr2 = ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * adv_t;
                let pg_loss = -surr1.min_pair(surr2).mean();

                // Clipped value loss (prevents critic overshoot in noisy stochastic TCG rollouts)
                let v_unclipped = (values.clone() - ret_t.clone()).powf_scalar(2.0);
                let v_clipped_pred =
                    old_val_t.clone() + (values - old_val_t).clamp(-cfg.clip_coef, cfg.clip_coef);
                let v_clipped = (v_clipped_pred - ret_t).powf_scalar(2.0);
                let v_loss = v_unclipped.max_pair(v_clipped).mean();

                let b_diff = belief_pred - priv_t;
                let belief_loss = (b_diff.clone() * b_diff).mean();

                let probs = log_probs.clone().exp() * msk_t.clone();
                let entropy = -(probs.clone() * log_probs.clone()).sum_dim(1).mean();

                let mut loss = pg_loss
                    + v_loss.mul_scalar(cfg.vf_coef)
                    + belief_loss.mul_scalar(cfg.belief_coef)
                    - entropy.mul_scalar(cfg.ent_coef);

                // DeepNash R-NaD masked KL(pi_theta || pi_reg) regularization
                if use_rnad {
                    let reg_lp_t = Tensor::<1>::from_data(mb_reg_lp.as_slice(), &train_device)
                        .reshape([m, ACTION_SPACE_SIZE]);
                    let kl_per_state = (probs * (log_probs - reg_lp_t) * msk_t).sum_dim(1);
                    let rnad_loss = kl_per_state.mean().mul_scalar(cfg.rnad_eta);
                    loss = loss + rnad_loss;
                }

                let loss_val: f32 = loss.clone().into_scalar::<f32>();
                total_loss_acc += loss_val;
                mb_count += 1;

                let grads = loss.backward();
                let grads = GradientsParams::from_grads(grads, &model);
                model = optim.step(cur_lr, model, grads);
            }
        }

        if cfg.pfsp_snapshot_every > 0 && update % cfg.pfsp_snapshot_every == 0 {
            if pool.len() >= cfg.pfsp_pool_size {
                pool.pop_front();
            }
            pool.push_back(PfspEntry::new(model.valid().to_device(infer_device)));
        }

        if cfg.log_every > 0 && (update == 1 || update % cfg.log_every == 0) {
            let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
            let sps = (global_steps as f64) / elapsed;
            let avg_loss = total_loss_acc / (mb_count.max(1) as f32);
            println!(
                "upd={update:05} | steps={global_steps:9} | sps={sps:7.0} | games={games_done:4} | pool={} | lr={cur_lr:.2e} | loss={avg_loss:.4}",
                pool.len()
            );
        }

        if cfg.eval_every > 0 && update % cfg.eval_every == 0 {
            let eval_net = model.valid().to_device(infer_device);
            let wr_rnd = evaluate_net(&eval_net, infer_device, false, 32, 0);
            let wr_srch = evaluate_net(&eval_net, infer_device, true, 16, 2);
            println!(
                "  >>> [Burn Eval @ upd={update}] vs Random: {:.1}% | vs Search(d=2): {:.1}%",
                wr_rnd * 100.0,
                wr_srch * 100.0
            );
        }

        if cfg.save_every > 0 && update % cfg.save_every == 0 {
            save_checkpoint(&model.valid().to_device(infer_device), &cfg.save_path);
        }
    }

    save_checkpoint(&model.valid().to_device(infer_device), &cfg.save_path);
    println!(
        "[Retaim SOTA-v2 Burn-RL] Saved final checkpoint to {}",
        cfg.save_path
    );
}
