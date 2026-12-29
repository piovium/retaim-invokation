# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stage-3 Doubly-Robust Expert Iteration (`DR-ExIt`) GPU-Batched Lookahead Trainer for `RetaimNetV7`.

Hardened per Red-Team B audit:
- **Unbiased value target (`P0-1`)**: `v_search = v_mix` (NOT `max_a Q`), eliminating the
  fast-vs-combat `+2b` sign-parity feedback loop; `oracle_win_logit` & `p_win_logit` BCE are
  strictly masked to `mc_valid & sp_mask` (zero self-bootstrap value inflation on truncated steps).
- **Observer-safe CRN multi-world determinization (`P0-2`, `P0-3`)**: Every lookahead world calls
  `expand_topk_*_into_ptrs(..., determinize_seed)` so opponent unattached/unrevealed cards, own
  draw pile, and RNG are re-randomized per world with CRN shared across a root's `K` siblings,
  averaging `Q(s, a)` across `num_worlds` (default `4`). Stochastic roots (`SwitchHands`,
  `RerollDice`, Round-0 `InitActives`) bypass lookahead policy boost (`pi_exit == pi_0`).
- **MCTS-compatible sharpness & exploration (`P0-4`)**: Safe defaults `c_scale=1.25`,
  `gumbel_top_k=0.75`, `beta_anchor=0.20`, `ent_coef=0.004`, `rounds=6`, and 50% frozen
  `anchor_net` opponent mix so `32x128` Gumbel SO-ISMCTS keeps healthy root entropy & anti-exploiter
  defenses.
- **Draw bugfix, unsynchronized warmup, aligned `v_jump`/`hji_cbf` & LR schedule (`P0-5`, `P1`)**:
  Explicit `has_fin` boolean fixes finished draws (`done == 1, winner == 255`); 128-step
  unsynchronized warmup precedes Round 1; `vf_coef=0.18`, `belief_coef=0.25`, `AdamW lr=4e-5`
  with linear warmup + cosine decay, and round-level calibration/entropy telemetry.

Usage:
    # Fast local CPU smoke test (< 10s)
    cd train && uv run python scripts/dr_exit_v7.py --smoke --out /tmp/dr_exit_smoke

    # Blackwell Stage-3 Canary Run (1-ply, 4 determinized worlds)
    cd train && uv run python scripts/dr_exit_v7.py \
        --init-from ../checkpoints/pt_bw_d384_l6_v7_s1.ema.safetensors \
        --decks decks/universal_v6.toml \
        --num-envs 1024 --rollout-steps 128 --k-actions 8 --lookahead-plies 1 \
        --num-worlds 4 --leaf-value pub --c-scale 1.25 --gumbel-top-k 0.75 \
        --alpha-mc 0.50 --beta-anchor 0.20 --ent-coef 0.004 --sample-temp 1.0 \
        --rounds 6 --epochs 2 --minibatch 4096 \
        --optimizer adamw --lr 4e-5 --weight-decay 1e-2 \
        --vf-coef 0.18 --belief-coef 0.25 --ema-decay 0.995 \
        --attn hybrid --compile default \
        --out ../checkpoints/pt_bw_d384_l6_v7_dr_exit_c1
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from retaim_train import _retaim_native as native
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
)
from retaim_train.model_v7 import (
    RetaimNetV7,
    RetaimNetV7Config,
    adt_mode_entropy,
    export_safetensors_v7,
    load_and_verify_safetensors_v7,
)
from retaim_train.pfsp import copy_state_into_net_
from retaim_train.sliced_muon import build_sliced_muon_param_groups, sliced_muon_coverage
from retaim_train.sliced_soap import SlicedSOAP
from retaim_train.train import (
    GLOBAL_GRAD_CLIP_NORM,
    V7_ADT_ENT_COEF,
    V7_BELIEF_STATIC_COEF,
    V7_HJI_CBF_COEF,
    V7_HJI_CBF_TAU,
    V7_V_JUMP_COEF,
    Z_LOSS_COEF,
    _compute_hji_downside_targets,
    _resolve_deck_spec,
    alloc_step_host_buf,
)

HL_VMIN = float(native.HL_VMIN)
HL_VMAX = float(native.HL_VMAX)


@dataclass
class DrExitConfig:
    init_from: str | None = None
    out: str = "../checkpoints/pt_bw_d384_l6_v7_dr_exit"
    decks: str | None = "decks/universal_v6.toml"
    mix_random: float = 0.05
    mutate_ratio: float = 0.15
    num_envs: int = 1024
    rollout_steps: int = 128
    warmup_steps: int = 128
    k_actions: int = 8
    lookahead_plies: int = 1
    num_worlds: int = 4
    leaf_value: str = "pub"  # "pub" | "oracle" | "blend"
    c_scale: float = 1.25
    alpha_mc: float = 0.50
    beta_anchor: float = 0.20
    ent_coef: float = 0.004
    anchor_opp_ratio: float = 0.50
    gumbel_top_k: float = 0.75
    sample_temp: float = 1.0
    rounds: int = 6
    epochs: int = 2
    minibatch: int = 4096
    eval_chunk: int = 8192
    lr: float = 4e-5
    min_lr_ratio: float = 0.25
    warmup_rounds: int = 1
    weight_decay: float = 1e-2
    optimizer: str = "adamw"  # "adamw" | "sliced-soap"
    soap_freq: int = 10
    vf_coef: float = 0.18
    belief_coef: float = 0.25
    ema_decay: float = 0.995
    compile_mode: str = "default"  # "none" | "default"
    precision: str = "bf16"  # "bf16" | "f16" | "f32"
    attn_backend: str = "hybrid"
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    seed: int = 42
    smoke: bool = False


def infer_v7_config_from_safetensors(path: str | Path, attn_backend: str) -> RetaimNetV7Config:
    """Read `RetaimNetV7Config` metadata from a v7 `.safetensors` checkpoint."""
    p = Path(path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if not meta:
        raise ValueError(f"Checkpoint {p} is missing safetensors metadata")

    def _b(key: str, default: bool) -> bool:
        val = meta.get(key)
        if val is None:
            return default
        return val.lower() == "true"

    def _i(key: str, default: int) -> int:
        val = meta.get(key)
        return default if val is None else int(val)

    return RetaimNetV7Config(
        d_model=_i("d_model", 384),
        n_heads=_i("n_heads", 6),
        n_layers=_i("n_layers", 6),
        use_relu_sq=_b("use_relu_sq", True),
        ffn_mult=_i("ffn_mult", 2),
        actor_h3_blocks=_i("actor_h3_blocks", 0),
        critic_h3_blocks=_i("critic_h3_blocks", 1),
        id_dropout=0.0,
        attn_backend=attn_backend,
        use_sheaf_bus=_b("use_sheaf_bus", True),
        use_r0_hypernet=_b("use_r0_hypernet", True),
        use_sheaf_sdpa=_b("use_sheaf_sdpa", False),
        use_mini_evoformer=_b("use_mini_evoformer", False),
        use_adt_modes=_b("use_adt_modes", True),
        use_structured_heads=_b("use_structured_heads", True),
        bus_channels=_i("bus_channels", 32),
        r0_d_model=_i("r0_d_model", 192),
        r0_n_heads=_i("r0_n_heads", 4),
        r0_n_layers=_i("r0_n_layers", 2),
        pair_dim=_i("pair_dim", 32),
        adt_num_modes=_i("adt_num_modes", 4),
    )


def hl_gauss_targets_torch(values: torch.Tensor) -> torch.Tensor:
    """Vectorized exact CDF-based HL-Gauss 31-bin target probabilities matching `rl_targets.rs`."""
    delta = (HL_VMAX - HL_VMIN) / float(HL_NUM_BINS - 1)
    sigma = 0.75 * delta
    edges = torch.linspace(
        HL_VMIN - 0.5 * delta,
        HL_VMAX + 0.5 * delta,
        HL_NUM_BINS + 1,
        device=values.device,
        dtype=torch.float32,
    )
    v = torch.nan_to_num(values.float(), nan=0.0, posinf=HL_VMAX, neginf=HL_VMIN).clamp(
        HL_VMIN, HL_VMAX
    )
    z = (edges.unsqueeze(0) - v.unsqueeze(1)) / (sigma * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf(z))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _select_leaf_value(v_oracle: torch.Tensor, p_win_prob: torch.Tensor, mode: str) -> torch.Tensor:
    v_pub = p_win_prob.float() * 2.0 - 1.0
    if mode == "pub":
        return v_pub
    v_ora = v_oracle.float().clamp(-1.0, 1.0)
    if mode == "oracle":
        return v_ora
    if mode == "blend":
        return 0.5 * v_pub + 0.5 * v_ora
    raise ValueError(f"Unknown leaf_value mode: {mode}")


def build_gumbel_exit_targets(
    log_pi_0: torch.Tensor,      # [N, 122] FP32
    mask_bool: torch.Tensor,     # [N, 122] bool
    v_root: torch.Tensor,        # [N] FP32 in [-1, 1]
    topk_idx: torch.Tensor,      # [N, K] int64
    q_vals: torch.Tensor,        # [N, K] FP32 in [-1, 1]
    valid_child: torch.Tensor,   # [N, K] bool
    c_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Gumbel-MuZero completed policy `pi_exit [N, 122]` and unbiased `v_search = v_mix`."""
    bsz = log_pi_0.shape[0]
    zeros_lp = torch.zeros_like(log_pi_0)
    pi_0 = torch.where(mask_bool, torch.exp(log_pi_0.float()), zeros_lp)
    pi_0 = pi_0 / pi_0.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    safe_idx = topk_idx.clamp(0, ACTION_SPACE_SIZE - 1)
    valid_f = valid_child.float()
    k_valid = valid_f.sum(dim=-1)  # [N]
    pi_topk = pi_0.gather(1, safe_idx) * valid_f
    sum_pi_vis = pi_topk.sum(dim=-1)

    weighted_q = (pi_topk * q_vals).sum(dim=-1) / sum_pi_vis.clamp_min(1e-8)
    unweighted_q = (q_vals * valid_f).sum(dim=-1) / k_valid.clamp_min(1.0)
    mean_q_vis = torch.where(sum_pi_vis > 1e-8, weighted_q, unweighted_q)

    has_search = k_valid > 0.5
    v_mix = torch.where(
        has_search, (v_root + k_valid * mean_q_vis) / (1.0 + k_valid), v_root
    ).clamp(-1.0, 1.0)

    q_completed = v_mix.unsqueeze(1).expand(bsz, ACTION_SPACE_SIZE).clone()
    q_scatter = torch.where(valid_child, q_vals, v_mix.unsqueeze(1))
    q_completed.scatter_(1, safe_idx, q_scatter)

    logits_exit = log_pi_0.float() + c_scale * (q_completed - v_mix.unsqueeze(1))
    logits_exit = torch.where(mask_bool, logits_exit, torch.full_like(logits_exit, -1e9))
    pi_exit = F.softmax(logits_exit, dim=-1)
    pi_exit = torch.where(mask_bool, pi_exit, zeros_lp)
    pi_exit = pi_exit / pi_exit.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Unbiased value target (P0-1): use v_mix instead of max_a Q to prevent +2b fast-action stall.
    v_search = v_mix
    return pi_exit, v_search, v_mix


def compute_dr_mc_targets(
    v_search_tn: torch.Tensor,   # [T, N] FP32 in [-1, 1]
    actor_tn: torch.Tensor,      # [T, N] uint8 (0 or 1)
    done_tn: torch.Tensor,       # [T, N] uint8 (0 or 1)
    winner_tn: torch.Tensor,     # [T, N] uint8 (0, 1, or 255 for draw)
    alpha_mc: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Doubly-Robust value target `v_dr [T, N]`, win probability `z_prob [T, N]`, and `mc_valid [T, N]`.

    Uses an explicit `has_fin` boolean (fixing the draw bug where `winner == 255` collided with
    "episode truncated"). For finished games (including draws):
        z_mc in {-1, 0, +1} (aligned to `actor_tn[t, e]`)
        v_dr = (1 - alpha_mc) * v_search + alpha_mc * z_mc
        z_prob = 0.5 * (z_mc + 1.0)
    For truncated episodes at the rollout boundary:
        v_dr = v_search
        z_prob = 0.5 * (v_search + 1.0)
        mc_valid = False
    """
    t_steps, n_envs = v_search_tn.shape
    device = v_search_tn.device
    v_dr = v_search_tn.clone()
    z_prob = 0.5 * (v_search_tn.clamp(-1.0, 1.0) + 1.0)
    mc_valid = torch.zeros((t_steps, n_envs), device=device, dtype=torch.bool)

    has_fin = torch.zeros((n_envs,), device=device, dtype=torch.bool)
    ep_winner = torch.full((n_envs,), 255, device=device, dtype=torch.uint8)
    for t in range(t_steps - 1, -1, -1):
        d = done_tn[t] == 1
        ep_winner = torch.where(d, winner_tn[t], ep_winner)
        has_fin = has_fin | d
        if has_fin.any():
            act = actor_tn[t]
            z_mc = torch.where(
                ep_winner == act,
                1.0,
                torch.where(ep_winner == (act ^ 1), -1.0, 0.0),
            )
            v_dr_t = (1.0 - alpha_mc) * v_search_tn[t] + alpha_mc * z_mc
            z_prob_t = 0.5 * (z_mc + 1.0)
            v_dr[t] = torch.where(has_fin, v_dr_t, v_dr[t])
            z_prob[t] = torch.where(has_fin, z_prob_t, z_prob[t])
            mc_valid[t] = has_fin
    return v_dr.clamp(-1.0, 1.0), z_prob.clamp(0.0, 1.0), mc_valid


def _eval_children_batched(
    model: RetaimNetV7,
    obs: torch.Tensor,
    priv: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    mask: torch.Tensor,
    dones_host: torch.Tensor,
    *,
    need_policy: bool,
    eval_chunk: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    rollout_fn: Callable[..., Any] | None = None,
    bootstrap_fn: Callable[..., Any] | None = None,
    bucket_size: int = 1,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Evaluate strictly live (`dones == 0`) children in static-bucketed chunks."""
    total = obs.shape[0]
    use_amp = amp_dtype is not None and device.type == "cuda"
    non_blocking = device.type == "cuda"
    v_ora_all = torch.zeros((total,), device=device, dtype=torch.float32)
    pwin_all = torch.full((total,), 0.5, device=device, dtype=torch.float32)
    lp_all = (
        torch.zeros((total, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
        if need_policy
        else None
    )

    live_idx_cpu = torch.nonzero(dones_host == 0, as_tuple=False).squeeze(-1)
    n_live = int(live_idx_cpu.numel())
    if n_live == 0:
        return lp_all, v_ora_all, pwin_all

    r_fn = rollout_fn if rollout_fn is not None else model.forward_rollout
    b_fn = bootstrap_fn if bootstrap_fn is not None else model.forward_bootstrap

    with torch.inference_mode():
        for start in range(0, n_live, eval_chunk):
            idx_chunk = live_idx_cpu[start : start + eval_chunk]
            n_chunk = int(idx_chunk.numel())
            if bucket_size > 1 and n_chunk % bucket_size != 0:
                pad_n = min(eval_chunk, ((n_chunk + bucket_size - 1) // bucket_size) * bucket_size)
                if pad_n > n_chunk:
                    idx_padded = torch.cat(
                        [idx_chunk, idx_chunk[:1].expand(pad_n - n_chunk)], dim=0
                    )
                else:
                    idx_padded = idx_chunk
            else:
                idx_padded = idx_chunk

            c_obs = obs.index_select(0, idx_padded).to(device, non_blocking=non_blocking)
            c_priv = priv.index_select(0, idx_padded).to(device, non_blocking=non_blocking)
            c_tok = tok.index_select(0, idx_padded).to(device, non_blocking=non_blocking)
            c_eq = eq.index_select(0, idx_padded).to(device, non_blocking=non_blocking)
            idx_dev = idx_chunk.to(device, non_blocking=non_blocking)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                if need_policy:
                    c_mask = mask.index_select(0, idx_padded).to(device, non_blocking=non_blocking)
                    c_lp, c_v_ora, c_pwin = r_fn(c_obs, c_tok, c_eq, c_priv, c_mask)
                    assert lp_all is not None
                    lp_all.index_copy_(0, idx_dev, c_lp[:n_chunk].float())
                else:
                    c_v_ora, c_pwin = b_fn(c_obs, c_tok, c_eq, c_priv)
            v_ora_all.index_copy_(0, idx_dev, c_v_ora[:n_chunk].float())
            pwin_all.index_copy_(0, idx_dev, c_pwin[:n_chunk].float())

    return lp_all, v_ora_all, pwin_all


def _perspective_child_q(
    root_actor: torch.Tensor,    # [N, K] uint8
    child_done: torch.Tensor,    # [N, K] uint8 (0=live, 1=term, 2=pad)
    child_winner: torch.Tensor,  # [N, K] uint8
    child_actor: torch.Tensor,   # [N, K] uint8
    child_v: torch.Tensor,       # [N, K] FP32 in [-1, 1]
) -> torch.Tensor:
    term_v = torch.where(
        child_winner == root_actor,
        1.0,
        torch.where(child_winner == (root_actor ^ 1), -1.0, 0.0),
    )
    live_v = torch.where(child_actor == root_actor, child_v, -child_v)
    return torch.where(child_done == 1, term_v, live_v)


def _sample_actions_from_probs(
    probs: torch.Tensor, mask_bool: torch.Tensor, temp: float
) -> torch.Tensor:
    """Sample strictly legal actions using masked Gumbel-max (never picks illegal moves)."""
    safe_probs = torch.where(mask_bool, probs.float(), torch.zeros_like(probs, dtype=torch.float32))
    safe_probs = safe_probs / safe_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if temp <= 0.0:
        masked_p = torch.where(mask_bool, safe_probs, torch.full_like(safe_probs, -1.0))
        return torch.argmax(masked_p, dim=-1).to(torch.int32)
    log_p = torch.log(safe_probs.clamp_min(1e-12))
    if temp != 1.0:
        log_p = log_p / temp
    log_p = torch.where(mask_bool, log_p, torch.full_like(log_p, float("-inf")))
    u = torch.empty_like(log_p).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    return torch.argmax(log_p + gumbel, dim=-1).to(torch.int32)


def _warmup_envs_unsynced(
    env: native.PyBatchEnv,
    anchor_net: RetaimNetV7,
    root_buf: dict[str, torch.Tensor],
    root_ptrs: native.StepBufPtrs,
    warmup_steps: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    anchor_policy_fn: Callable[..., Any] | None = None,
) -> None:
    """Advance envs by `warmup_steps` using `anchor_net` to break Round-0 synchronization."""
    if warmup_steps <= 0:
        return
    n_envs = env.num_envs()
    use_amp = amp_dtype is not None and device.type == "cuda"
    non_blocking = device.type == "cuda"
    a_pol = anchor_policy_fn if anchor_policy_fn is not None else anchor_net.forward_policy
    with torch.inference_mode():
        for _ in range(warmup_steps):
            r_obs = root_buf["obs"].to(device, non_blocking=non_blocking)
            r_tok = root_buf["tok"].to(device, non_blocking=non_blocking)
            r_eq = root_buf["eq"].to(device, non_blocking=non_blocking)
            r_mask = root_buf["mask"].to(device, non_blocking=non_blocking)
            mask_bool = r_mask > 0.5
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lp, _ = a_pol(r_obs, r_tok, r_eq, r_mask)
            probs = torch.where(mask_bool, torch.exp(lp.float()), torch.zeros_like(lp.float()))
            acts = _sample_actions_from_probs(probs, mask_bool, 1.0)
            root_buf["actions_in"].copy_(acts.to(device="cpu", dtype=torch.int32))
            env.step_range_into_ptrs(0, n_envs, root_buf["actions_in"].data_ptr(), False, root_ptrs)


def _det_world_seed(base_seed: int, round_idx: int, step_t: int, world_idx: int) -> int:
    s = (
        (base_seed + 1) * 1_000_003
        + round_idx * 10_007
        + step_t * 97
        + world_idx
        + 1
    ) & 0xFFFF_FFFF_FFFF_FFFF
    return s if s != 0 else 1


def collect_dr_exit_round(
    env: native.PyBatchEnv,
    teacher_net: RetaimNetV7,
    anchor_net: RetaimNetV7,
    root_buf: dict[str, torch.Tensor],
    root_ptrs: native.StepBufPtrs,
    child1_buf: dict[str, torch.Tensor],
    child1_ptrs: native.StepBufPtrs,
    child2_buf: dict[str, torch.Tensor] | None,
    child2_ptrs: native.StepBufPtrs | None,
    actions1_host: torch.Tensor,
    actions2_host: torch.Tensor | None,
    cfg: DrExitConfig,
    round_idx: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    teacher_rollout_fn: Callable[..., Any] | None = None,
    teacher_bootstrap_fn: Callable[..., Any] | None = None,
    anchor_policy_fn: Callable[..., Any] | None = None,
    eval_bucket_size: int = 1,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Collect `[N_learn]` DR-ExIt transitions using observer-safe multi-world determinized lookahead."""
    n_envs = cfg.num_envs
    t_steps = cfg.rollout_steps
    k = cfg.k_actions
    plies = cfg.lookahead_plies
    n_worlds = max(1, cfg.num_worlds)
    use_amp = amp_dtype is not None and device.type == "cuda"
    non_blocking = device.type == "cuda"
    obs_store_dtype = (
        torch.bfloat16 if (amp_dtype == torch.bfloat16 and device.type == "cuda") else torch.float32
    )

    # Anti-forgetting opponent mix: symmetric SP on [0..n_sp), frozen anchor opp on [n_sp..n_envs)
    n_sp = max(1, round(n_envs * (1.0 - max(0.0, min(0.95, cfg.anchor_opp_ratio)))))
    env_is_sp = torch.zeros((n_envs,), device=device, dtype=torch.bool)
    env_is_sp[:n_sp] = True
    learner_seat = torch.arange(n_envs, device=device, dtype=torch.uint8) & 1

    # Pre-allocated storage on target device
    s_obs = torch.empty((t_steps, n_envs, ACTOR_OBS_DIM), device=device, dtype=obs_store_dtype)
    s_priv = torch.empty((t_steps, n_envs, PRIVILEGED_DIM), device=device, dtype=obs_store_dtype)
    s_tok = torch.empty((t_steps, n_envs, NUM_ENTITY_TOKENS), device=device, dtype=torch.int32)
    s_eq = torch.empty((t_steps, n_envs, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
    s_mask = torch.empty((t_steps, n_envs, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    s_pi_exit = torch.empty((t_steps, n_envs, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    s_anchor_lp = torch.empty((t_steps, n_envs, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    s_v_search = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32)
    s_v_old = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32)
    s_pwin_prob = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32)
    s_actor = torch.empty((t_steps, n_envs), device=device, dtype=torch.uint8)
    s_done = torch.empty((t_steps, n_envs), device=device, dtype=torch.uint8)
    s_winner = torch.empty((t_steps, n_envs), device=device, dtype=torch.uint8)
    s_learn_mask = torch.empty((t_steps, n_envs), device=device, dtype=torch.bool)
    s_sp_mask = torch.empty((t_steps, n_envs), device=device, dtype=torch.bool)

    expand_sec = 0.0
    nn_sec = 0.0
    total_valid_expansions = 0
    total_term_probes = 0
    total_finished_games = 0
    sum_kl_improve = 0.0
    sum_stoch_frac = 0.0
    sum_root_ent = 0.0
    sum_root_top1 = 0.0

    t_roll_fn = teacher_rollout_fn if teacher_rollout_fn is not None else teacher_net.forward_rollout
    t_boot_fn = (
        teacher_bootstrap_fn if teacher_bootstrap_fn is not None else teacher_net.forward_bootstrap
    )
    a_pol_fn = anchor_policy_fn if anchor_policy_fn is not None else anchor_net.forward_policy

    t0_round = time.perf_counter()
    for t in range(t_steps):
        r_obs = root_buf["obs"].to(device, non_blocking=non_blocking)
        r_priv = root_buf["priv"].to(device, non_blocking=non_blocking)
        r_tok = root_buf["tok"].to(device, non_blocking=non_blocking)
        r_eq = root_buf["eq"].to(device, non_blocking=non_blocking)
        r_mask = root_buf["mask"].to(device, non_blocking=non_blocking)
        r_actors = root_buf["next_actors"].to(device, non_blocking=non_blocking)
        r_cur_rounds = root_buf["cur_rounds"].to(device, non_blocking=non_blocking)

        t_nn0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_pi_0, v_ora_0, pwin_0 = t_roll_fn(r_obs, r_tok, r_eq, r_priv, r_mask)
            anchor_lp, _ = a_pol_fn(r_obs, r_tok, r_eq, r_mask)
        log_pi_0 = log_pi_0.float()
        v_ora_0 = v_ora_0.float()
        pwin_0 = pwin_0.float()
        anchor_lp = anchor_lp.float()
        v_root = _select_leaf_value(v_ora_0, pwin_0, cfg.leaf_value)
        nn_sec += time.perf_counter() - t_nn0

        # Select top-K legal actions by log pi_0(a|s) (plus Gumbel exploration)
        mask_bool = r_mask > 0.5
        n_legal = mask_bool.sum(dim=-1)
        scores = torch.where(mask_bool, log_pi_0, torch.full_like(log_pi_0, -1e9))
        if cfg.gumbel_top_k > 0.0:
            u = torch.empty_like(scores).uniform_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            scores = torch.where(mask_bool, scores + cfg.gumbel_top_k * gumbel, scores)
        _, topk_idx = torch.topk(scores, k=k, dim=-1)  # [N, K]

        # Determine learner turns before expansion so anchor-opponent turns never pay lookahead cost.
        is_learner_turn = env_is_sp | (r_actors == learner_seat)

        # Bypass lookahead policy boost on stochastic roots (Mulligan 68..100, RerollDice 100..116,
        # and Round-0 InitActives 0..3) so we never memorize single-seed luck or top-of-deck peeks.
        is_stochastic = (r_mask[:, 68:116].sum(dim=-1) > 0.5) | (
            (r_cur_rounds == 0) & (r_mask[:, 0:3].sum(dim=-1) > 0.5)
        )
        sum_stoch_frac += float(is_stochastic.float().mean().item())
        slot_valid = (
            mask_bool.gather(1, topk_idx)
            & (n_legal.unsqueeze(1) > 1)
            & (~is_stochastic.unsqueeze(1))
            & is_learner_turn.unsqueeze(1)
        )
        actions1 = torch.where(slot_valid, topk_idx, torch.full_like(topk_idx, -1))
        actions1_host.copy_(actions1.to(dtype=torch.int64, device="cpu"))

        root_actor_nk = r_actors.unsqueeze(1).expand(n_envs, k)
        q_sum = torch.zeros((n_envs, k), device=device, dtype=torch.float32)
        q_cnt = torch.zeros((n_envs, k), device=device, dtype=torch.float32)

        for w in range(n_worlds):
            det_seed = _det_world_seed(cfg.seed, round_idx, t, w)
            t_ex0 = time.perf_counter()
            env.expand_topk_into_ptrs(n_envs, k, actions1_host.data_ptr(), child1_ptrs, det_seed)
            expand_sec += time.perf_counter() - t_ex0

            c1_dones = child1_buf["dones"].to(device, non_blocking=non_blocking).view(n_envs, k)
            c1_winners = child1_buf["winners"].to(device, non_blocking=non_blocking).view(n_envs, k)
            c1_actors = child1_buf["next_actors"].to(device, non_blocking=non_blocking).view(n_envs, k)

            t_nn1 = time.perf_counter()
            c1_lp, c1_v_ora, c1_pwin = _eval_children_batched(
                teacher_net,
                child1_buf["obs"],
                child1_buf["priv"],
                child1_buf["tok"],
                child1_buf["eq"],
                child1_buf["mask"],
                child1_buf["dones"],
                need_policy=(plies >= 2),
                eval_chunk=cfg.eval_chunk,
                device=device,
                amp_dtype=amp_dtype,
                rollout_fn=t_roll_fn,
                bootstrap_fn=t_boot_fn,
                bucket_size=eval_bucket_size,
            )
            nn_sec += time.perf_counter() - t_nn1

            v_child1 = _select_leaf_value(c1_v_ora, c1_pwin, cfg.leaf_value).view(n_envs, k)
            q_w = _perspective_child_q(root_actor_nk, c1_dones, c1_winners, c1_actors, v_child1)
            w_valid = (c1_dones != 2) & slot_valid
            total_valid_expansions += int(w_valid.sum().item())
            total_term_probes += int(((c1_dones == 1) & w_valid).sum().item())

            if plies >= 2:
                assert (
                    c1_lp is not None
                    and child2_buf is not None
                    and child2_ptrs is not None
                    and actions2_host is not None
                )
                a2_greedy = torch.argmax(c1_lp, dim=-1).view(n_envs, k)
                need_ply2 = w_valid & (c1_dones == 0)
                actions2 = torch.where(need_ply2, a2_greedy, torch.full_like(a2_greedy, -1))
                actions2_host.copy_(actions2.to(dtype=torch.int64, device="cpu"))

                t_ex2 = time.perf_counter()
                env.expand_topk_2ply_into_ptrs(
                    n_envs, k, actions1_host.data_ptr(), actions2_host.data_ptr(), child2_ptrs, det_seed
                )
                expand_sec += time.perf_counter() - t_ex2

                c2_dones = child2_buf["dones"].to(device, non_blocking=non_blocking).view(n_envs, k)
                c2_winners = child2_buf["winners"].to(device, non_blocking=non_blocking).view(n_envs, k)
                c2_actors = child2_buf["next_actors"].to(device, non_blocking=non_blocking).view(n_envs, k)

                t_nn2 = time.perf_counter()
                _, c2_v_ora, c2_pwin = _eval_children_batched(
                    teacher_net,
                    child2_buf["obs"],
                    child2_buf["priv"],
                    child2_buf["tok"],
                    child2_buf["eq"],
                    child2_buf["mask"],
                    child2_buf["dones"],
                    need_policy=False,
                    eval_chunk=cfg.eval_chunk,
                    device=device,
                    amp_dtype=amp_dtype,
                    rollout_fn=t_roll_fn,
                    bootstrap_fn=t_boot_fn,
                    bucket_size=eval_bucket_size,
                )
                nn_sec += time.perf_counter() - t_nn2

                v_child2 = _select_leaf_value(c2_v_ora, c2_pwin, cfg.leaf_value).view(n_envs, k)
                q2_w = _perspective_child_q(root_actor_nk, c2_dones, c2_winners, c2_actors, v_child2)
                use_ply2 = need_ply2 & (c2_dones != 2)
                q_w = torch.where(use_ply2, q2_w, q_w)
                total_term_probes += int(((c2_dones == 1) & use_ply2).sum().item())

            q_sum = q_sum + torch.where(w_valid, q_w, torch.zeros_like(q_w))
            q_cnt = q_cnt + w_valid.float()
            # Ensure all async pinned DMA reads finish before world w+1 overwrites child buffers.
            if device.type == "cuda":
                torch.cuda.current_stream().synchronize()

        valid_child = q_cnt > 0.5
        q_vals = torch.where(valid_child, q_sum / q_cnt.clamp_min(1.0), torch.zeros_like(q_sum))

        # Gumbel-MuZero completed improved policy + unbiased v_search = v_mix
        pi_exit, v_search, _ = build_gumbel_exit_targets(
            log_pi_0, mask_bool, v_root, topk_idx, q_vals, valid_child, cfg.c_scale
        )
        zeros_lp = torch.zeros_like(log_pi_0)
        lp_0_safe = torch.where(mask_bool, log_pi_0, zeros_lp)
        pi_0_safe = torch.where(mask_bool, torch.exp(lp_0_safe), zeros_lp)
        kl_imp = (
            pi_exit * (torch.log(pi_exit.clamp_min(1e-12)) - lp_0_safe)
        ).sum(dim=-1).mean()
        sum_kl_improve += float(kl_imp.item())
        sum_root_ent += float(-(pi_0_safe * lp_0_safe).sum(dim=-1).mean().item())
        sum_root_top1 += float(pi_0_safe.max(dim=-1).values.mean().item())

        s_obs[t] = r_obs.to(obs_store_dtype)
        s_priv[t] = r_priv.to(obs_store_dtype)
        s_tok[t] = r_tok
        s_eq[t] = r_eq
        s_mask[t] = r_mask
        s_pi_exit[t] = pi_exit
        s_anchor_lp[t] = anchor_lp
        s_v_search[t] = v_search
        # Keep s_v_old aligned with v_root's head so v_jump/hji_cbf never mix oracle & public values.
        s_v_old[t] = v_root
        s_pwin_prob[t] = pwin_0
        s_actor[t] = r_actors
        s_learn_mask[t] = is_learner_turn
        s_sp_mask[t] = env_is_sp

        # Execute learner action (`pi_exit`) on learner turns and `anchor_net` on anchor turns
        acts_learner = _sample_actions_from_probs(pi_exit, mask_bool, cfg.sample_temp)
        if n_sp < n_envs:
            anchor_probs = torch.where(mask_bool, torch.exp(anchor_lp), zeros_lp)
            acts_anchor = _sample_actions_from_probs(anchor_probs, mask_bool, cfg.sample_temp)
            acts_exec = torch.where(is_learner_turn, acts_learner, acts_anchor)
        else:
            acts_exec = acts_learner
        root_buf["actions_in"].copy_(acts_exec.to(device="cpu", dtype=torch.int32))
        env.step_range_into_ptrs(0, n_envs, root_buf["actions_in"].data_ptr(), False, root_ptrs)

        step_done = root_buf["dones"].to(device, non_blocking=non_blocking)
        step_win = root_buf["winners"].to(device, non_blocking=non_blocking)
        s_done[t] = step_done
        s_winner[t] = step_win
        total_finished_games += int((step_done == 1).sum().item())

    # Doubly-Robust Monte-Carlo backward pass + 8-horizon HJI-CBF downside targets + HL-Gauss
    v_dr_tn, z_prob_tn, mc_valid_tn = compute_dr_mc_targets(
        s_v_search, s_actor, s_done, s_winner, cfg.alpha_mc
    )
    downside_tgt = _compute_hji_downside_targets(s_v_old, v_dr_tn, s_actor, s_done == 1)

    total_all = t_steps * n_envs
    hl_tgt_all = hl_gauss_targets_torch(v_dr_tn.reshape(total_all))

    # Filter strictly to learner-turn transitions so anchor-opponent moves are never trained
    learn_flat = s_learn_mask.reshape(total_all)
    sp_flat = s_sp_mask.reshape(total_all)
    mc_valid_flat = mc_valid_tn.reshape(total_all)
    pwin_flat = s_pwin_prob.reshape(total_all)
    z_prob_flat = z_prob_tn.reshape(total_all)

    # Calibration diagnostics on symmetric SP finished-game steps
    cal_mask = mc_valid_flat & sp_flat
    if bool(cal_mask.any()):
        brier_mc = float(((pwin_flat[cal_mask] - z_prob_flat[cal_mask]) ** 2).mean().item())
        pwin_bias = float((pwin_flat[cal_mask] - z_prob_flat[cal_mask]).mean().item())
    else:
        brier_mc = float("nan")
        pwin_bias = float("nan")

    batch = {
        "obs": s_obs.reshape(total_all, ACTOR_OBS_DIM)[learn_flat],
        "priv": s_priv.reshape(total_all, PRIVILEGED_DIM)[learn_flat],
        "tok": s_tok.reshape(total_all, NUM_ENTITY_TOKENS)[learn_flat],
        "eq": s_eq.reshape(total_all, CHAR_EQUIP_SLOTS)[learn_flat],
        "mask": s_mask.reshape(total_all, ACTION_SPACE_SIZE)[learn_flat],
        "pi_exit": s_pi_exit.reshape(total_all, ACTION_SPACE_SIZE)[learn_flat],
        "anchor_lp": s_anchor_lp.reshape(total_all, ACTION_SPACE_SIZE)[learn_flat],
        "v_dr": v_dr_tn.reshape(total_all)[learn_flat],
        "z_prob": z_prob_flat[learn_flat],
        "v_old": s_v_old.reshape(total_all)[learn_flat],
        "hl_tgt": hl_tgt_all[learn_flat],
        "downside_tgt": downside_tgt.reshape(total_all, downside_tgt.shape[-1])[learn_flat],
        "mc_valid": mc_valid_flat[learn_flat],
        "sp_mask": sp_flat[learn_flat],
    }
    round_sec = time.perf_counter() - t0_round
    stats = {
        "round_sec": round_sec,
        "expand_ms": expand_sec * 1000.0,
        "nn_ms": nn_sec * 1000.0,
        "expansions": float(total_valid_expansions),
        "expand_kps": (total_valid_expansions / max(expand_sec, 1e-9)) / 1000.0,
        "term_probes": float(total_term_probes),
        "finished_games": float(total_finished_games),
        "learn_rows": float(int(learn_flat.sum().item())),
        "mc_grounded_frac": float(mc_valid_tn.float().mean().item()),
        "stoch_frac": sum_stoch_frac / max(t_steps, 1),
        "kl_improve": sum_kl_improve / max(t_steps, 1),
        "root_ent": sum_root_ent / max(t_steps, 1),
        "root_top1": sum_root_top1 / max(t_steps, 1),
        "brier_mc": brier_mc,
        "pwin_bias": pwin_bias,
    }
    return batch, stats


def build_dr_exit_optimizers(
    model: RetaimNetV7, cfg: DrExitConfig, device: torch.device
) -> list[torch.optim.Optimizer]:
    fused = device.type == "cuda"
    if cfg.optimizer == "sliced-soap":
        muon_groups, adam_groups = build_sliced_muon_param_groups(
            model,
            lr=cfg.lr,
            momentum=0.95,
            weight_decay=cfg.weight_decay,
            adamw_lr=cfg.lr,
            adamw_wd=cfg.weight_decay,
        )
        soap_groups = [{k: v for k, v in grp.items() if k != "momentum"} for grp in muon_groups]
        opts: list[torch.optim.Optimizer] = []
        if soap_groups:
            opts.append(
                SlicedSOAP(
                    soap_groups,
                    lr=cfg.lr,
                    weight_decay=cfg.weight_decay,
                    precondition_frequency=cfg.soap_freq,
                    max_precond_dim=cfg.d_model,
                )
            )
        if adam_groups:
            opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, fused=fused))
        cov = sliced_muon_coverage(model, muon_groups)
        print(
            f"[DR-ExIt] SlicedSOAP(freq={cfg.soap_freq}) coverage: "
            f"{cov['muon_params']:,}/{cov['total_params']:,} ({cov['coverage_frac'] * 100:.1f}%)"
        )
        return opts
    if cfg.optimizer == "adamw":
        decay: list[torch.Tensor] = []
        nodecay: list[torch.Tensor] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            if p.ndim >= 2 and "emb" not in lname and "norm" not in lname and "bias" not in lname:
                decay.append(p)
            else:
                nodecay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": cfg.weight_decay})
        if nodecay:
            groups.append({"params": nodecay, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=cfg.lr, fused=fused)]
    raise ValueError(f"Unknown optimizer: {cfg.optimizer} (expected sliced-soap or adamw)")


def _set_warmup_cosine_lr(
    optimizers: list[torch.optim.Optimizer],
    base_lrs: list[list[float]],
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        mult = float(step + 1) / float(warmup_steps)
    else:
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    cur_lr = 0.0
    for opt, lrs in zip(optimizers, base_lrs, strict=True):
        for pg, base_lr in zip(opt.param_groups, lrs, strict=True):
            pg["lr"] = base_lr * mult
            cur_lr = pg["lr"]
    return cur_lr


def compute_dr_exit_loss(
    model: torch.nn.Module | Callable[..., Any],
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    priv: torch.Tensor,
    mask: torch.Tensor,
    pi_exit: torch.Tensor,
    anchor_lp: torch.Tensor,
    v_dr: torch.Tensor,
    z_prob: torch.Tensor,
    v_old: torch.Tensor,
    hl_tgt: torch.Tensor,
    downside_tgt: torch.Tensor,
    mc_valid: torch.Tensor,
    sp_mask: torch.Tensor,
    belief_col_w: torch.Tensor,
    *,
    beta_anchor: float,
    vf_coef: float,
    belief_coef: float,
    ent_coef: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Stage-3 DR-ExIt distillation loss with branchless MC-gated value BCE."""
    use_amp = amp_dtype is not None and obs.is_cuda
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = (
            model.forward_all(obs, tok, eq, priv, mask)
            if isinstance(model, torch.nn.Module)
            else model(obs, tok, eq, priv, mask)
        )

    lp = out.log_probs.float()
    m_bool = mask > 0.5
    zeros = torch.zeros_like(lp)

    # 1. Policy forward-KL: KL(pi_exit || pi_theta) + anchor KL(pi_anchor || pi_theta) - ent_coef*H
    lp_safe = torch.where(m_bool, lp, zeros)
    pi_theta = torch.where(m_bool, torch.exp(lp_safe), zeros)
    pi_safe = torch.where(m_bool, pi_exit.float(), zeros)
    log_pi_exit = torch.where(m_bool, torch.log(pi_safe.clamp_min(1e-12)), zeros)
    kl_exit = (pi_safe * (log_pi_exit - lp_safe)).sum(dim=-1).mean()

    anc_f = torch.where(m_bool, anchor_lp.float(), zeros)
    anc_p = torch.where(m_bool, torch.exp(anc_f), zeros)
    kl_anchor = (anc_p * (anc_f - lp_safe)).sum(dim=-1).mean()
    policy_ent = -(pi_theta * lp_safe).sum(dim=-1).mean()

    # Shift-invariant legal-logit z-loss for numerical stability
    n_legal = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_legal_lp = lp_safe.sum(dim=1, keepdim=True) / n_legal
    centered_lp = (lp_safe - mean_legal_lp) * mask
    z_loss = ((centered_lp * centered_lp).sum(dim=1) / n_legal.squeeze(1)).mean()

    # 2. Value heads (P0-1): branchless masked means (zero device-to-host syncs inside step)
    zero_s = torch.zeros((), device=obs.device, dtype=torch.float32)
    sp_f = sp_mask.float()
    sp_denom = sp_f.sum().clamp_min(1.0)
    val_f = (mc_valid & sp_mask).float()
    val_denom = val_f.sum().clamp_min(1.0)

    v_log_probs = F.log_softmax(out.v_oracle_logits.float(), dim=1)
    hl_rows = -(hl_tgt.float() * v_log_probs).sum(dim=1)
    v_oracle_hl_loss = (hl_rows * sp_f).sum() / sp_denom

    oracle_win_rows = F.binary_cross_entropy_with_logits(
        out.oracle_win_logit.float(), z_prob.float(), reduction="none"
    )
    oracle_win_loss = (oracle_win_rows * val_f).sum() / val_denom
    p_win_rows = F.binary_cross_entropy_with_logits(
        out.p_win_logit.float(), z_prob.float(), reduction="none"
    )
    p_win_loss = (p_win_rows * val_f).sum() / val_denom
    v_loss = v_oracle_hl_loss + 0.5 * oracle_win_loss + p_win_loss

    # 3. Permutation-invariant 3-part Belief Head loss
    priv_f32 = priv.float()
    h_32 = F.smooth_l1_loss(
        out.belief_pred.float()[:, :32], priv_f32[:, :32], beta=1.0, reduction="none"
    )
    dice_bag_row = (h_32 * belief_col_w).sum(dim=1)
    bucket_row = F.binary_cross_entropy_with_logits(
        out.belief_pred.float()[:, 32:], priv_f32[:, 32:], reduction="none"
    ).mean(dim=1)
    belief_loss = (dice_bag_row + bucket_row).mean()

    # 4. v7 Structured Aux Heads (`belief_static`, `hji_cbf`, `v_jump`, `adt_mode_entropy`)
    v7_aux = zero_s
    if out.belief_static is not None:
        bs_h32 = F.smooth_l1_loss(
            out.belief_static.float()[:, :32], priv_f32[:, :32], beta=1.0, reduction="none"
        )
        bs_dice = (bs_h32 * belief_col_w).sum(dim=1)
        bs_bkt = F.binary_cross_entropy_with_logits(
            out.belief_static.float()[:, 32:], priv_f32[:, 32:], reduction="none"
        ).mean(dim=1)
        v7_aux = v7_aux + V7_BELIEF_STATIC_COEF * (bs_dice + bs_bkt).mean()
    if out.v_jump is not None:
        v_jump_tgt = v_dr - v_old
        vj_rows = (out.v_jump.float() - v_jump_tgt.float()).square()
        v7_aux = v7_aux + V7_V_JUMP_COEF * ((vj_rows * sp_f).sum() / sp_denom)
    if out.hji_cbf is not None:
        ds = (
            downside_tgt
            if downside_tgt.shape == out.hji_cbf.shape
            else torch.minimum(v_old, v_dr).unsqueeze(1).expand_as(out.hji_cbf)
        )
        diff = ds.float() - out.hji_cbf.float()
        w_exp = torch.where(diff < 0.0, 1.0 - V7_HJI_CBF_TAU, V7_HJI_CBF_TAU)
        hji_rows = (w_exp * diff.square()).mean(dim=-1)
        v7_aux = v7_aux + V7_HJI_CBF_COEF * ((hji_rows * sp_f).sum() / sp_denom)
    if out.mode_probs is not None:
        v7_aux = v7_aux - V7_ADT_ENT_COEF * adt_mode_entropy(out.mode_probs)

    total = (
        kl_exit
        + beta_anchor * kl_anchor
        - ent_coef * policy_ent
        + vf_coef * v_loss
        + belief_coef * belief_loss
        + v7_aux
        + Z_LOSS_COEF * z_loss
    )
    metrics = {
        "total": total.detach(),
        "kl_exit": kl_exit.detach(),
        "kl_anchor": kl_anchor.detach(),
        "ent": policy_ent.detach(),
        "v_loss": v_loss.detach(),
        "v_hl": v_oracle_hl_loss.detach(),
        "belief": belief_loss.detach(),
        "v7_aux": v7_aux.detach(),
    }
    return total, metrics


def _update_ema_(ema_state: dict[str, torch.Tensor], model: RetaimNetV7, decay: float) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in ema_state and ema_state[k].is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                ema_state[k] = v.detach().float().clone()


def run_dr_exit(cfg: DrExitConfig) -> dict[str, Any]:
    if cfg.smoke:
        cfg.d_model = 64
        cfg.n_heads = 4
        cfg.n_layers = 2
        cfg.num_envs = 8
        cfg.rollout_steps = 16
        cfg.warmup_steps = 8
        cfg.k_actions = 4
        cfg.lookahead_plies = 2
        cfg.num_worlds = 2
        cfg.anchor_opp_ratio = 0.25
        cfg.rounds = 2
        cfg.epochs = 3
        cfg.minibatch = 32
        cfg.eval_chunk = 64
        cfg.lr = 1.5e-3
        cfg.warmup_rounds = 1
        cfg.soap_freq = 2
        cfg.decks = None
        cfg.compile_mode = "none"
        cfg.precision = "f32"
        cfg.attn_backend = "math"

    torch.manual_seed(cfg.seed)
    use_cuda = torch.cuda.is_available() and not cfg.smoke
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype: torch.dtype | None = None
    if use_cuda:
        if cfg.precision == "bf16":
            amp_dtype = torch.bfloat16
        elif cfg.precision == "f16":
            amp_dtype = torch.float16
    attn_backend = cfg.attn_backend if use_cuda else "math"

    if cfg.init_from is not None:
        net_cfg = infer_v7_config_from_safetensors(cfg.init_from, attn_backend=attn_backend)
        init_sd = load_and_verify_safetensors_v7(cfg.init_from, net_cfg, device=device)
        student_net = RetaimNetV7(net_cfg).to(device)
        student_net.load_state_dict(init_sd)
        print(f"[DR-ExIt] Loaded verified v7 checkpoint: {cfg.init_from}")
    else:
        net_cfg = RetaimNetV7Config.v7_locked(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ffn_mult=cfg.ffn_mult,
            actor_h3_blocks=cfg.actor_h3_blocks,
            critic_h3_blocks=cfg.critic_h3_blocks,
            attn_backend=attn_backend,
        )
        student_net = RetaimNetV7(net_cfg).to(device)
        print(
            f"[DR-ExIt] Initialized fresh RetaimNetV7(v7_locked d={net_cfg.d_model} "
            f"h={net_cfg.n_heads} L={net_cfg.n_layers}) on {device}"
        )

    anchor_net = copy.deepcopy(student_net).to(device).eval()
    teacher_net = copy.deepcopy(student_net).to(device).eval()
    for p in anchor_net.parameters():
        p.requires_grad_(False)
    for p in teacher_net.parameters():
        p.requires_grad_(False)

    ema_state = {k: v.detach().float().clone() for k, v in student_net.state_dict().items()}
    optimizers = build_dr_exit_optimizers(student_net, cfg, device)
    base_lrs = [[float(pg["lr"]) for pg in opt.param_groups] for opt in optimizers]

    use_compile = use_cuda and cfg.compile_mode != "none"
    eval_bucket_size = min(1024, cfg.eval_chunk) if use_compile else 1
    teacher_rollout_fn: Callable[..., Any] = (
        torch.compile(teacher_net.forward_rollout, mode=cfg.compile_mode)
        if use_compile
        else teacher_net.forward_rollout
    )
    teacher_bootstrap_fn: Callable[..., Any] = (
        torch.compile(teacher_net.forward_bootstrap, mode=cfg.compile_mode)
        if use_compile
        else teacher_net.forward_bootstrap
    )
    anchor_policy_fn: Callable[..., Any] = (
        torch.compile(anchor_net.forward_policy, mode=cfg.compile_mode)
        if use_compile
        else anchor_net.forward_policy
    )
    student_all_fn: Callable[..., Any] = (
        torch.compile(student_net.forward_all, mode=cfg.compile_mode)
        if use_compile
        else student_net.forward_all
    )

    belief_col_w = torch.zeros((1, 32), device=device, dtype=torch.float32)
    belief_col_w[:, :8] = 1.0 / 8.0
    belief_col_w[:, 8:] = 1.0 / 24.0

    deck_spec = _resolve_deck_spec(cfg.decks)
    env = native.PyBatchEnv(
        cfg.num_envs,
        cfg.seed,
        0.0,
        deck_spec,
        cfg.mix_random,
        cfg.mutate_ratio,
        None,
        0.0,
        1.0,
    )

    use_bf16_buf = use_cuda and cfg.precision == "bf16"
    root_buf, root_ptrs = alloc_step_host_buf(cfg.num_envs, is_bf16=use_bf16_buf, pin=use_cuda)
    child1_buf, child1_ptrs = alloc_step_host_buf(
        cfg.num_envs * cfg.k_actions, is_bf16=use_bf16_buf, pin=use_cuda
    )
    child2_buf, child2_ptrs = (
        alloc_step_host_buf(cfg.num_envs * cfg.k_actions, is_bf16=use_bf16_buf, pin=use_cuda)
        if cfg.lookahead_plies >= 2
        else (None, None)
    )
    actions1_host = torch.empty((cfg.num_envs, cfg.k_actions), dtype=torch.int64, pin_memory=use_cuda)
    actions2_host = (
        torch.empty((cfg.num_envs, cfg.k_actions), dtype=torch.int64, pin_memory=use_cuda)
        if cfg.lookahead_plies >= 2
        else None
    )
    env.encode_all_into_ptrs(root_ptrs)
    if cfg.warmup_steps > 0:
        print(f"[DR-ExIt] Warming up {cfg.num_envs} envs for {cfg.warmup_steps} unsynced steps...")
        _warmup_envs_unsynced(
            env,
            anchor_net,
            root_buf,
            root_ptrs,
            cfg.warmup_steps,
            device,
            amp_dtype,
            anchor_policy_fn=anchor_policy_fn,
        )

    out_stem = Path(cfg.out)
    out_model_path = (
        out_stem if out_stem.suffix == ".safetensors" else Path(f"{out_stem}.safetensors")
    )
    out_ema_path = out_model_path.with_name(f"{out_model_path.stem}.ema.safetensors")

    est_rows_per_round = max(
        1, int(cfg.num_envs * cfg.rollout_steps * (1.0 - 0.5 * max(0.0, min(0.95, cfg.anchor_opp_ratio))))
    )
    est_mb = min(cfg.minibatch, est_rows_per_round)
    est_steps_per_round = max(1, cfg.epochs * max(1, est_rows_per_round // est_mb))
    total_opt_steps = max(1, cfg.rounds * est_steps_per_round)
    warmup_opt_steps = max(0, min(total_opt_steps, cfg.warmup_rounds * est_steps_per_round))
    opt_step = 0

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for rnd in range(1, cfg.rounds + 1):
        batch, c_stats = collect_dr_exit_round(
            env,
            teacher_net,
            anchor_net,
            root_buf,
            root_ptrs,
            child1_buf,
            child1_ptrs,
            child2_buf,
            child2_ptrs,
            actions1_host,
            actions2_host,
            cfg,
            rnd,
            device,
            amp_dtype,
            teacher_rollout_fn=teacher_rollout_fn,
            teacher_bootstrap_fn=teacher_bootstrap_fn,
            anchor_policy_fn=anchor_policy_fn,
            eval_bucket_size=eval_bucket_size,
        )

        student_net.train()
        total_n = batch["obs"].shape[0]
        mb = min(cfg.minibatch, total_n)
        epoch_logs: list[dict[str, float]] = []
        last_lr = cfg.lr

        for _ep in range(cfg.epochs):
            perm = torch.randperm(total_n, device=device)
            ep_acc: dict[str, torch.Tensor] = {}
            n_steps = 0
            stop = total_n - (total_n % mb) if total_n >= mb else total_n
            for start in range(0, stop, mb):
                idx = perm[start : start + mb]
                last_lr = _set_warmup_cosine_lr(
                    optimizers,
                    base_lrs,
                    opt_step,
                    total_opt_steps,
                    warmup_opt_steps,
                    cfg.min_lr_ratio,
                )
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                loss, m = compute_dr_exit_loss(
                    student_all_fn,
                    batch["obs"][idx],
                    batch["tok"][idx],
                    batch["eq"][idx],
                    batch["priv"][idx],
                    batch["mask"][idx],
                    batch["pi_exit"][idx],
                    batch["anchor_lp"][idx],
                    batch["v_dr"][idx],
                    batch["z_prob"][idx],
                    batch["v_old"][idx],
                    batch["hl_tgt"][idx],
                    batch["downside_tgt"][idx],
                    batch["mc_valid"][idx],
                    batch["sp_mask"][idx],
                    belief_col_w,
                    beta_anchor=cfg.beta_anchor,
                    vf_coef=cfg.vf_coef,
                    belief_coef=cfg.belief_coef,
                    ent_coef=cfg.ent_coef,
                    amp_dtype=amp_dtype,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student_net.parameters(), GLOBAL_GRAD_CLIP_NORM)
                for opt in optimizers:
                    opt.step()
                _update_ema_(ema_state, student_net, cfg.ema_decay)
                opt_step += 1
                for k_m, v_m in m.items():
                    ep_acc[k_m] = ep_acc[k_m] + v_m if k_m in ep_acc else v_m
                n_steps += 1
            denom = max(n_steps, 1)
            epoch_logs.append({k_m: float(v_m.item()) / denom for k_m, v_m in ep_acc.items()})

        copy_state_into_net_(teacher_net, ema_state)
        teacher_net.eval()

        first_ep = epoch_logs[0]
        last_ep = epoch_logs[-1]
        rec = {
            "round": rnd,
            "lr": last_lr,
            "collect": c_stats,
            "epoch_first": first_ep,
            "epoch_last": last_ep,
        }
        history.append(rec)
        print(
            f"[DR-ExIt r={rnd:02d}/{cfg.rounds:02d}] "
            f"exp={c_stats['expand_ms']:.1f}ms ({c_stats['expand_kps']:.1f}k/s w={cfg.num_worlds} term={int(c_stats['term_probes'])}) | "
            f"mc={c_stats['mc_grounded_frac'] * 100:.0f}% stoch={c_stats['stoch_frac'] * 100:.0f}% "
            f"ent={c_stats['root_ent']:.3f} top1={c_stats['root_top1']:.3f} "
            f"brier={c_stats['brier_mc']:.4f} bias={c_stats['pwin_bias']:+.4f} lr={last_lr:.2e} | "
            f"loss {first_ep['total']:.4f}->{last_ep['total']:.4f} "
            f"(kl_exit {first_ep['kl_exit']:.4f}->{last_ep['kl_exit']:.4f}, "
            f"kl_anc {last_ep['kl_anchor']:.4f}, v {last_ep['v_loss']:.4f}, "
            f"bel {last_ep['belief']:.4f}, v7aux {last_ep['v7_aux']:.4f})"
        )

    export_safetensors_v7(student_net.state_dict(), out_model_path, net_cfg, dtype=torch.float32)
    export_safetensors_v7(ema_state, out_ema_path, net_cfg, dtype=torch.float32)
    load_and_verify_safetensors_v7(out_model_path, net_cfg, device="cpu")
    load_and_verify_safetensors_v7(out_ema_path, net_cfg, device="cpu")
    elapsed = time.perf_counter() - t_start
    print(
        f"[DR-ExIt] Done in {elapsed:.2f}s | exported & verified: "
        f"{out_model_path} & {out_ema_path}"
    )

    summary = {
        "config": asdict(cfg),
        "net_cfg": net_cfg.metadata_dict(),
        "out_model": str(out_model_path),
        "out_ema": str(out_ema_path),
        "elapsed_sec": elapsed,
        "history": history,
    }
    report_path = out_model_path.with_suffix(".dr_exit.json")
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> DrExitConfig:
    p = argparse.ArgumentParser(
        description="Stage-3 Doubly-Robust Expert Iteration (DR-ExIt) for RetaimNetV7"
    )
    p.add_argument("--init-from", type=str, default=None, help="Initial verified v7 .safetensors checkpoint")
    p.add_argument("--out", type=str, default="../checkpoints/pt_bw_d384_l6_v7_dr_exit", help="Output checkpoint stem")
    p.add_argument("--decks", type=str, default="decks/universal_v6.toml")
    p.add_argument("--mix-random", type=float, default=0.05)
    p.add_argument("--mutate-ratio", type=float, default=0.15)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--warmup-steps", type=int, default=128)
    p.add_argument("--k-actions", type=int, default=8, choices=range(1, 17), metavar="1..16")
    p.add_argument("--lookahead-plies", type=int, default=1, choices=(1, 2))
    p.add_argument("--num-worlds", type=int, default=4)
    p.add_argument("--leaf-value", type=str, default="pub", choices=("pub", "oracle", "blend"))
    p.add_argument("--c-scale", type=float, default=1.25)
    p.add_argument("--alpha-mc", type=float, default=0.50)
    p.add_argument("--beta-anchor", type=float, default=0.20)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--anchor-opp-ratio", type=float, default=0.50)
    p.add_argument("--gumbel-top-k", type=float, default=0.75)
    p.add_argument("--sample-temp", type=float, default=1.0)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--eval-chunk", type=int, default=8192)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.25)
    p.add_argument("--warmup-rounds", type=int, default=1)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--optimizer", type=str, default="adamw", choices=("adamw", "sliced-soap"))
    p.add_argument("--soap-freq", type=int, default=10)
    p.add_argument("--vf-coef", type=float, default=0.18)
    p.add_argument("--belief-coef", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument(
        "--compile",
        dest="compile_mode",
        type=str,
        default="default",
        choices=("none", "default"),
    )
    p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "f16", "f32"))
    p.add_argument(
        "--attn",
        dest="attn_backend",
        type=str,
        default="hybrid",
        choices=("hybrid", "efficient", "sdpa", "flex", "math"),
    )
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--heads", dest="n_heads", type=int, default=6)
    p.add_argument("--layers", dest="n_layers", type=int, default=6)
    p.add_argument("--ffn-mult", type=int, default=2)
    p.add_argument("--actor-h3-blocks", type=int, default=0)
    p.add_argument("--critic-h3-blocks", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Fast <10s CPU verification with d=64 h=4 L=2")
    ns = p.parse_args(argv)
    return DrExitConfig(**vars(ns))


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    run_dr_exit(cfg)


if __name__ == "__main__":
    main()
