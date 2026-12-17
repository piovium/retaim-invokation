# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Asymmetric Self-Play PPO + PFSP Opponent Pool trainer for Retaim Invokation.

Features:
- Automatic device selection: CUDA (GCP L4/A100) -> MPS (M4 Mac) -> CPU
- Powered by Rust Rayon `retaim_py.BatchEnv` (full 156-char / 2,004-def registry, 8 meta decks)
- Asymmetric Actor-Critic + Auxiliary Opponent Belief Loss (card & dice counting)
- Prioritized Fictitious Self-Play (PFSP) snapshot opponent pool to prevent cyclic forgetting
- Built-in periodic evaluation vs Random & Rust Alpha-Beta Search(d=2)
- Spot-VM-safe checkpointing + optional GCS sync (`--gcs-bucket gs://...`)
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import retaim_py
from retaim_ai.model import RetaimNet, select_device


@torch.no_grad()
def evaluate_vs_opponent(
    net: RetaimNet,
    device: torch.device,
    opponent: str = "random",
    num_games: int = 32,
    search_depth: int = 2,
) -> tuple[float, float]:
    """Evaluate `net` (alternating seats 0/1) vs 'random' or 'search'. Returns (win_rate, avg_steps)."""
    net.eval()
    env = retaim_py.BatchEnv(num_games, seed=99991 if opponent == "search" else 77773, hp_shaping_coef=0.0)
    actor_obs, token_ids, _, masks, actors = env.reset_all()
    model_seats = np.array([i % 2 for i in range(num_games)], dtype=np.uint8)
    finished = np.zeros(num_games, dtype=bool)
    step_counts = np.zeros(num_games, dtype=np.int32)
    wins = 0
    rng = np.random.default_rng(12345)

    for _ in range(1200):
        if finished.all():
            break
        obs_t = torch.from_numpy(actor_obs).to(device)
        tok_t = torch.from_numpy(token_ids).to(device=device, dtype=torch.long)
        msk_t = torch.from_numpy(masks).to(device)
        logits, _ = net.forward_actor(obs_t, tok_t, msk_t)
        model_acts = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)

        if opponent == "search":
            opp_acts = env.search_actions_batch(search_depth)
        else:
            # Uniform random over valid actions per env
            opp_acts = np.empty(num_games, dtype=np.int64)
            for i in range(num_games):
                valid = np.flatnonzero(masks[i])
                opp_acts[i] = int(valid[rng.integers(0, len(valid))]) if len(valid) > 0 else 57

        is_model_turn = actors == model_seats
        chosen = np.where(is_model_turn, model_acts, opp_acts)

        actor_obs, token_ids, _, masks, actors, _, _, dones, winners = env.step_batch(chosen)
        step_counts += (~finished).astype(np.int32)
        newly_done = dones & (~finished)
        if newly_done.any():
            wins += int(((winners == model_seats) & newly_done).sum())
            finished |= newly_done

    net.train()
    total_done = max(1, int(finished.sum()))
    return wins / total_done, float(step_counts[finished].mean()) if finished.any() else 0.0


def sync_to_gcs(local_path: Path, gcs_bucket: str | None) -> None:
    if not gcs_bucket:
        return
    dst = f"{gcs_bucket.rstrip('/')}/{local_path.name}"
    subprocess.run(["gsutil", "-q", "cp", str(local_path), dst], check=False)


def train(cfg: dict) -> None:
    device = select_device(cfg.get("device", "auto"))
    num_envs = int(cfg["num_envs"])
    rollout_steps = int(cfg["rollout_steps"])
    total_updates = int(cfg["total_updates"])
    minibatch_size = int(cfg["minibatch_size"])
    ppo_epochs = int(cfg["ppo_epochs"])
    lr = float(cfg["lr"])
    gamma = float(cfg.get("gamma", 0.995))
    gae_lambda = float(cfg.get("gae_lambda", 0.95))
    clip_coef = float(cfg.get("clip_coef", 0.2))
    ent_coef = float(cfg.get("ent_coef", 0.015))
    vf_coef = float(cfg.get("vf_coef", 0.5))
    belief_coef = float(cfg.get("belief_coef", 0.25))
    hp_shaping = float(cfg.get("hp_shaping_coef", 0.01))
    pool_max_size = int(cfg.get("pfsp_pool_size", 6))
    pool_snapshot_every = int(cfg.get("pfsp_snapshot_every", 20))
    pfsp_env_frac = float(cfg.get("pfsp_env_frac", 0.25))
    save_dir = Path(cfg.get("save_dir", "checkpoints"))
    save_dir.mkdir(parents=True, exist_ok=True)
    gcs_bucket = cfg.get("gcs_bucket")

    print(
        f"[Retaim PPO] device={device} | num_envs={num_envs} | rollout_steps={rollout_steps} "
        f"| d_model={cfg['d_model']} | n_layers={cfg['n_layers']} | catalog={retaim_py.CATALOG_SIZE}",
        flush=True,
    )

    env = retaim_py.BatchEnv(num_envs, seed=int(cfg.get("seed", 42)), hp_shaping_coef=hp_shaping)
    net = RetaimNet(
        global_dim=retaim_py.GLOBAL_FEAT_DIM,
        num_tokens=retaim_py.NUM_ENTITY_TOKENS,
        token_feat_dim=retaim_py.TOKEN_FEAT_DIM,
        privileged_dim=retaim_py.PRIVILEGED_DIM,
        action_dim=retaim_py.ACTION_SPACE_SIZE,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
    ).to(device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    start_update = 1

    resume_path = cfg.get("resume")
    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt.get("update", 0)) + 1
        print(f"[Retaim PPO] Resumed from {resume_path} at update {start_update}", flush=True)

    # PFSP historical opponent snapshot pool (stored on CPU, loaded to device when active)
    opponent_pool: deque[dict[str, torch.Tensor]] = deque(maxlen=pool_max_size)
    pfsp_net = copy.deepcopy(net).to(device)
    pfsp_net.eval()
    pfsp_count = int(num_envs * pfsp_env_frac)
    rng = np.random.default_rng(int(cfg.get("seed", 42)) + 101)

    obs_buf = torch.zeros((rollout_steps, num_envs, retaim_py.ACTOR_OBS_DIM), dtype=torch.float32)
    tok_buf = torch.zeros((rollout_steps, num_envs, retaim_py.NUM_ENTITY_TOKENS), dtype=torch.long)
    priv_buf = torch.zeros((rollout_steps, num_envs, retaim_py.PRIVILEGED_DIM), dtype=torch.float32)
    mask_buf = torch.zeros((rollout_steps, num_envs, retaim_py.ACTION_SPACE_SIZE), dtype=torch.bool)
    act_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.long)
    logp_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
    val_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
    rew_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
    done_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.bool)
    actor_id_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.uint8)
    trainable_buf = torch.ones((rollout_steps, num_envs), dtype=torch.bool)

    actor_obs, token_ids, critic_priv, masks, cur_actors = env.reset_all()
    global_steps = (start_update - 1) * rollout_steps * num_envs
    t0 = time.perf_counter()

    for update in range(start_update, total_updates + 1):
        # Linear LR annealing down to 10% of initial lr
        frac = 1.0 - (update - 1) / max(1, total_updates)
        cur_lr = lr * (0.1 + 0.9 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Refresh historical PFSP opponent for the `pfsp_count` league envs
        use_pfsp = pfsp_count > 0 and len(opponent_pool) > 0
        if use_pfsp:
            pick = int(rng.integers(0, len(opponent_pool)))
            pfsp_net.load_state_dict(opponent_pool[pick])
            pfsp_net.eval()

        # ---- 1. Self-play + PFSP Rollout ----
        net.eval()
        games_finished = 0
        for step_i in range(rollout_steps):
            obs_t = torch.from_numpy(actor_obs)
            tok_t = torch.from_numpy(token_ids).long()
            priv_t = torch.from_numpy(critic_priv)
            msk_t = torch.from_numpy(masks)

            obs_buf[step_i] = obs_t
            tok_buf[step_i] = tok_t
            priv_buf[step_i] = priv_t
            mask_buf[step_i] = msk_t
            actor_id_buf[step_i] = torch.from_numpy(cur_actors)

            with torch.no_grad():
                action, logp, _, val, _ = net.get_action_and_value(
                    obs_t.to(device),
                    tok_t.to(device),
                    priv_t.to(device),
                    msk_t.to(device),
                )
                action = action.cpu()
                logp = logp.cpu()
                val = val.cpu()

                # In PFSP slice [0..pfsp_count), seat 1 is played by historical snapshot
                step_trainable = torch.ones(num_envs, dtype=torch.bool)
                if use_pfsp:
                    opp_turn = (torch.from_numpy(cur_actors[:pfsp_count]) == 1)
                    if opp_turn.any():
                        opp_indices = torch.nonzero(opp_turn, as_tuple=False).squeeze(-1)
                        opp_act, _, _, _, _ = pfsp_net.get_action_and_value(
                            obs_t[opp_indices].to(device),
                            tok_t[opp_indices].to(device),
                            priv_t[opp_indices].to(device),
                            msk_t[opp_indices].to(device),
                        )
                        action[opp_indices] = opp_act.cpu()
                        step_trainable[opp_indices] = False

            act_buf[step_i] = action
            logp_buf[step_i] = logp
            val_buf[step_i] = val
            trainable_buf[step_i] = step_trainable

            (
                actor_obs,
                token_ids,
                critic_priv,
                masks,
                cur_actors,
                _,
                rewards,
                dones,
                _,
            ) = env.step_batch(action.numpy().astype(np.int64))

            rew_buf[step_i] = torch.from_numpy(rewards)
            done_buf[step_i] = torch.from_numpy(dones)
            games_finished += int(dones.sum())

        global_steps += rollout_steps * num_envs

        # ---- 2. Two-Player Zero-Sum Sign-Aware GAE ----
        with torch.no_grad():
            _, _, _, next_val, _ = net.get_action_and_value(
                torch.from_numpy(actor_obs).to(device),
                torch.from_numpy(token_ids).long().to(device),
                torch.from_numpy(critic_priv).to(device),
                torch.from_numpy(masks).to(device),
            )
            next_val = next_val.cpu()
        next_actor_t = torch.from_numpy(cur_actors)

        advantages = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(num_envs, dtype=torch.float32)
        for t in reversed(range(rollout_steps)):
            non_terminal = (~done_buf[t]).float()
            nv = next_val if t == rollout_steps - 1 else val_buf[t + 1]
            na = next_actor_t if t == rollout_steps - 1 else actor_id_buf[t + 1]
            same_player = (na == actor_id_buf[t]).float() * 2.0 - 1.0
            delta = rew_buf[t] + gamma * non_terminal * same_player * nv - val_buf[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * same_player * last_gae
            advantages[t] = last_gae
        returns = advantages + val_buf

        # ---- 3. PPO + Auxiliary Belief Update (only on trainable samples) ----
        net.train()
        flat_trainable = trainable_buf.view(-1)
        valid_idx = torch.nonzero(flat_trainable, as_tuple=False).squeeze(-1)
        batch_size = int(valid_idx.numel())

        b_obs = obs_buf.view(-1, retaim_py.ACTOR_OBS_DIM)[valid_idx]
        b_tok = tok_buf.view(-1, retaim_py.NUM_ENTITY_TOKENS)[valid_idx]
        b_priv = priv_buf.view(-1, retaim_py.PRIVILEGED_DIM)[valid_idx]
        b_mask = mask_buf.view(-1, retaim_py.ACTION_SPACE_SIZE)[valid_idx]
        b_act = act_buf.view(-1)[valid_idx]
        b_logp = logp_buf.view(-1)[valid_idx]
        b_adv = advantages.view(-1)[valid_idx]
        b_ret = returns.view(-1)[valid_idx]

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        pg_loss_acc = 0.0
        v_loss_acc = 0.0
        ent_acc = 0.0
        belief_acc = 0.0
        mb_count = 0

        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size)
            for start in range(0, batch_size, minibatch_size):
                idx = perm[start : start + minibatch_size]
                _, new_logp, entropy, new_val, belief_pred = net.get_action_and_value(
                    b_obs[idx].to(device),
                    b_tok[idx].to(device),
                    b_priv[idx].to(device),
                    b_mask[idx].to(device),
                    action=b_act[idx].to(device),
                )
                ratio = (new_logp - b_logp[idx].to(device)).exp()
                adv_mb = b_adv[idx].to(device)
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                v_loss = F.mse_loss(new_val, b_ret[idx].to(device))
                belief_loss = F.mse_loss(belief_pred, b_priv[idx].to(device))
                ent_loss = entropy.mean()

                loss = pg_loss + vf_coef * v_loss + belief_coef * belief_loss - ent_coef * ent_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

                pg_loss_acc += float(pg_loss.item())
                v_loss_acc += float(v_loss.item())
                ent_acc += float(ent_loss.item())
                belief_acc += float(belief_loss.item())
                mb_count += 1

        if pool_snapshot_every > 0 and update % pool_snapshot_every == 0:
            opponent_pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

        elapsed = time.perf_counter() - t0
        sps = (rollout_steps * num_envs * (update - start_update + 1)) / max(elapsed, 1e-6)
        if update % int(cfg.get("log_every", 5)) == 0 or update == start_update:
            print(
                f"upd={update:05d} | steps={global_steps:>10,d} | sps={sps:>7,.0f} | "
                f"games={games_finished:4d} | pool={len(opponent_pool)} | pg={pg_loss_acc/mb_count:+.4f} | "
                f"vf={v_loss_acc/mb_count:.4f} | belief={belief_acc/mb_count:.4f} | "
                f"ent={ent_acc/mb_count:.3f}",
                flush=True,
            )

        eval_every = int(cfg.get("eval_every", 25))
        if eval_every > 0 and update % eval_every == 0:
            wr_rnd, _ = evaluate_vs_opponent(net, device, opponent="random", num_games=32)
            wr_srch, _ = evaluate_vs_opponent(net, device, opponent="search", num_games=24, search_depth=2)
            print(
                f"  >>> [Eval @ upd={update}] vs Random: {wr_rnd*100:.1f}% | vs Search(d=2): {wr_srch*100:.1f}%",
                flush=True,
            )

        save_every = int(cfg.get("save_every", 25))
        if save_every > 0 and update % save_every == 0:
            ckpt_path = save_dir / "ckpt_latest.pt"
            torch.save(
                {
                    "update": update,
                    "global_steps": global_steps,
                    "config": cfg,
                    "model": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                ckpt_path,
            )
            sync_to_gcs(ckpt_path, gcs_bucket)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Retaim Invokation AI with Asymmetric PPO + PFSP")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path")
    parser.add_argument("--gcs-bucket", type=str, default=None, help="Optional gs:// bucket for Spot VM sync")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.resume:
        cfg["resume"] = args.resume
    if args.gcs_bucket:
        cfg["gcs_bucket"] = args.gcs_bucket
    train(cfg)


if __name__ == "__main__":
    main()
