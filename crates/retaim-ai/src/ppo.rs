// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Pure-Rust Asymmetric Self-Play PPO + PFSP Opponent Pool trainer powered by Burn 0.22 + Rayon.
// End-to-end pure Rust: Rayon BatchEnv -> Burn TensorData -> GPU/CPU Autodiff -> binary checkpoint.

use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::TensorData;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM};
use retaim_core::rng::MinStdRng;

use crate::model::{RetaimNet, RetaimNetConfig};
use crate::vec_env::RustBatchEnv;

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
            hp_shaping: 0.015,
            d_model: 128,
            n_heads: 4,
            n_layers: 3,
            pfsp_pool_size: 6,
            pfsp_snapshot_every: 15,
            log_every: 5,
            eval_every: 20,
            save_every: 20,
            save_path: "checkpoints/burn_latest".to_string(),
            seed: 42,
        }
    }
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

fn argmax_masked(log_probs_row: &[f32], mask_row: &[f32]) -> usize {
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
    let mut step_out = env.reset_all();
    let mut finished = vec![false; num_games];
    let mut wins = 0usize;
    let mut rng = MinStdRng::new(12345);

    for _ in 0..1200 {
        if finished.iter().all(|&f| f) {
            break;
        }
        let obs_t = Tensor::<2>::from_data(
            TensorData::new(step_out.actor_obs.clone(), [num_games, ACTOR_OBS_DIM]),
            infer_device,
        );
        let tok_t = Tensor::<2, Int>::from_data(
            TensorData::new(step_out.token_ids.clone(), [num_games, NUM_ENTITY_TOKENS]),
            infer_device,
        );
        let msk_t = Tensor::<2>::from_data(
            TensorData::new(
                step_out.action_mask_f32.clone(),
                [num_games, ACTION_SPACE_SIZE],
            ),
            infer_device,
        );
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

        let mut chosen = vec![57usize; num_games];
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

        step_out = env.step_batch(&chosen);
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
    let mut optim = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
        .init();

    let mut env = RustBatchEnv::new(cfg.num_envs, cfg.seed, cfg.hp_shaping);
    let mut step_out = env.reset_all();
    let mut rng = MinStdRng::new(cfg.seed.wrapping_mul(997) + 17);

    let mut pool: VecDeque<RetaimNet> = VecDeque::with_capacity(cfg.pfsp_pool_size);
    let pfsp_envs = cfg.num_envs / 4;

    let n = cfg.num_envs;
    let t_steps = cfg.rollout_steps;
    let batch_total = n * t_steps;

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

    let start_time = Instant::now();
    let mut global_steps = 0usize;

    println!(
        "[Retaim Burn-RL] pure-Rust PPO | device={infer_device:?} | num_envs={n} | rollout_steps={t_steps} | d_model={} | layers={} | registry={}c/{}s/{}cards",
        cfg.d_model,
        cfg.n_layers,
        retaim_core::FULL_REGISTRY.characters.len(),
        retaim_core::FULL_REGISTRY.skills.len(),
        retaim_core::FULL_REGISTRY.cards.len(),
    );

    for update in 1..=cfg.total_updates {
        let lr_frac = 1.0 - ((update - 1) as f64) / (cfg.total_updates.max(1) as f64);
        let cur_lr = cfg.lr * (0.1 + 0.9 * lr_frac);

        // Inference snapshot on plain (no-autodiff) device for blazing-fast rollouts
        let infer_net = model.valid().to_device(infer_device);
        let pfsp_opp = if !pool.is_empty() && pfsp_envs > 0 {
            Some(&pool[rng.next_bound(pool.len())])
        } else {
            None
        };

        // ---- 1. Pure-Rust Rollout ----
        let mut games_done = 0usize;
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

            let obs_t = Tensor::<2>::from_data(
                TensorData::new(step_out.actor_obs.clone(), [n, ACTOR_OBS_DIM]),
                infer_device,
            );
            let tok_t = Tensor::<2, Int>::from_data(
                TensorData::new(step_out.token_ids.clone(), [n, NUM_ENTITY_TOKENS]),
                infer_device,
            );
            let priv_t = Tensor::<2>::from_data(
                TensorData::new(step_out.critic_priv.clone(), [n, PRIVILEGED_DIM]),
                infer_device,
            );
            let msk_t = Tensor::<2>::from_data(
                TensorData::new(step_out.action_mask_f32.clone(), [n, ACTION_SPACE_SIZE]),
                infer_device,
            );

            let (lp_t, val_t, _) =
                infer_net.forward_all(obs_t.clone(), tok_t.clone(), priv_t, msk_t.clone());
            let lp_vec: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();
            let val_vec: Vec<f32> = val_t.into_data().try_to_vec().unwrap();

            let opp_lp_vec: Option<Vec<f32>> = pfsp_opp.map(|opp_net| {
                let (olp, _) = opp_net.forward_policy(
                    obs_t.slice([0..pfsp_envs, 0..ACTOR_OBS_DIM]),
                    tok_t.slice([0..pfsp_envs, 0..NUM_ENTITY_TOKENS]),
                    msk_t.slice([0..pfsp_envs, 0..ACTION_SPACE_SIZE]),
                );
                olp.into_data().try_to_vec().unwrap()
            });

            let mut step_acts = vec![57usize; n];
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

            step_out = env.step_batch(&step_acts);
            rew_buf[row_off..row_off + n].copy_from_slice(&step_out.rewards);
            done_buf[row_off..row_off + n].copy_from_slice(&step_out.dones);
            games_done += step_out.dones.iter().filter(|&&d| d).count();
        }
        global_steps += batch_total;

        // ---- 2. Bootstrap final values + Zero-Sum Sign-Aware GAE ----
        let next_vals: Vec<f32> = {
            let obs_t = Tensor::<2>::from_data(
                TensorData::new(step_out.actor_obs.clone(), [n, ACTOR_OBS_DIM]),
                infer_device,
            );
            let tok_t = Tensor::<2, Int>::from_data(
                TensorData::new(step_out.token_ids.clone(), [n, NUM_ENTITY_TOKENS]),
                infer_device,
            );
            let priv_t = Tensor::<2>::from_data(
                TensorData::new(step_out.critic_priv.clone(), [n, PRIVILEGED_DIM]),
                infer_device,
            );
            let msk_t = Tensor::<2>::from_data(
                TensorData::new(step_out.action_mask_f32.clone(), [n, ACTION_SPACE_SIZE]),
                infer_device,
            );
            let (_, v, _) = infer_net.forward_all(obs_t, tok_t, priv_t, msk_t);
            v.into_data().try_to_vec().unwrap()
        };

        let mut advantages = vec![0.0f32; batch_total];
        let mut returns = vec![0.0f32; batch_total];
        let mut last_gae = vec![0.0f32; n];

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

        // ---- 3. Burn 0.22 Autodiff PPO + Belief Update ----
        let mut perm: Vec<usize> = (0..batch_total).collect();
        let mut total_loss_acc = 0.0f32;
        let mut mb_count = 0usize;

        for _ in 0..cfg.ppo_epochs {
            rng.shuffle(&mut perm);
            for chunk in perm.chunks(cfg.minibatch_size) {
                let m = chunk.len();
                let mut mb_obs = Vec::with_capacity(m * ACTOR_OBS_DIM);
                let mut mb_tok = Vec::with_capacity(m * NUM_ENTITY_TOKENS);
                let mut mb_priv = Vec::with_capacity(m * PRIVILEGED_DIM);
                let mut mb_mask = Vec::with_capacity(m * ACTION_SPACE_SIZE);
                let mut mb_act = Vec::with_capacity(m);
                let mut mb_old_lp = Vec::with_capacity(m);
                let mut mb_adv = Vec::with_capacity(m);
                let mut mb_ret = Vec::with_capacity(m);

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
                    mb_act.push(act_buf[idx]);
                    mb_old_lp.push(logp_buf[idx]);
                    mb_adv.push(advantages[idx]);
                    mb_ret.push(returns[idx]);
                }

                let obs_t = Tensor::<2>::from_data(
                    TensorData::new(mb_obs, [m, ACTOR_OBS_DIM]),
                    &train_device,
                );
                let tok_t = Tensor::<2, Int>::from_data(
                    TensorData::new(mb_tok, [m, NUM_ENTITY_TOKENS]),
                    &train_device,
                );
                let priv_t = Tensor::<2>::from_data(
                    TensorData::new(mb_priv, [m, PRIVILEGED_DIM]),
                    &train_device,
                );
                let msk_t = Tensor::<2>::from_data(
                    TensorData::new(mb_mask, [m, ACTION_SPACE_SIZE]),
                    &train_device,
                );
                let act_t =
                    Tensor::<2, Int>::from_data(TensorData::new(mb_act, [m, 1]), &train_device);
                let old_lp_t =
                    Tensor::<1>::from_data(TensorData::new(mb_old_lp, [m]), &train_device);
                let adv_t = Tensor::<1>::from_data(TensorData::new(mb_adv, [m]), &train_device);
                let ret_t = Tensor::<1>::from_data(TensorData::new(mb_ret, [m]), &train_device);

                let (log_probs, values, belief_pred) =
                    model.forward_all(obs_t, tok_t, priv_t.clone(), msk_t.clone());

                let new_lp = log_probs.clone().gather(1, act_t).squeeze_dim::<1>(1);
                let ratio = (new_lp - old_lp_t).exp();
                let surr1 = ratio.clone() * adv_t.clone();
                let surr2 = ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * adv_t;
                let pg_loss = -surr1.min_pair(surr2).mean();

                let v_diff = values - ret_t;
                let v_loss = (v_diff.clone() * v_diff).mean();

                let b_diff = belief_pred - priv_t;
                let belief_loss = (b_diff.clone() * b_diff).mean();

                let probs = log_probs.clone().exp() * msk_t;
                let entropy = -(probs * log_probs).sum_dim(1).mean();

                let loss = pg_loss
                    + v_loss.mul_scalar(cfg.vf_coef)
                    + belief_loss.mul_scalar(cfg.belief_coef)
                    - entropy.mul_scalar(cfg.ent_coef);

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
            pool.push_back(model.valid().to_device(infer_device));
        }

        if update == 1 || (cfg.log_every > 0 && update % cfg.log_every == 0) {
            let sps = (global_steps as f64) / start_time.elapsed().as_secs_f64().max(1e-6);
            println!(
                "upd={update:05} | steps={global_steps:>9} | sps={sps:>7.0} | games={games_done:4} | pool={} | loss={:+.4}",
                pool.len(),
                total_loss_acc / (mb_count.max(1) as f32)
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
        "[Retaim Burn-RL] Saved final checkpoint to {}",
        cfg.save_path
    );
}
