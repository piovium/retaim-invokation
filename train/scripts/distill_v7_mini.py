# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Knowledge distillation trainer for `v7.0-mini` (`RetaimNetV7`, `d=192, h=4, L=4`).

Distills a frozen `RetaimNetV7` teacher (e.g. `d=384, h=6, L=6`) into a compact
`v7_locked` student (`d=192, h=4, L=4`, `r0_d_model=128, r0_n_heads=4, r0_n_layers=2`)
using online DAgger rollouts in `PyBatchEnv`, full-head soft-target alignment blended
with finished-game Monte-Carlo outcomes, `SlicedSOAP` (or `AdamW`), cosine LR decay,
EMA tracking, and atomic fail-closed `export_safetensors_v7`.

Usage:
    # Fast local CPU smoke test (< 10s)
    cd train && uv run python scripts/distill_v7_mini.py --smoke --out /tmp/v7_mini_smoke

    # Blackwell distillation from v7.0 champion EMA checkpoint (~655k transitions)
    cd train && uv run python scripts/distill_v7_mini.py \
        --teacher ../checkpoints/pt_bw_d384_l6_v7_final.ema.safetensors \
        --out ../checkpoints/pt_bw_d192_l4_v7_mini \
        --decks decks/universal_v6.toml \
        --num-envs 1024 --rollout-steps 64 --rounds 10 --epochs 3 --minibatch 1024 \
        --optimizer sliced-soap --soap-freq 10 --lr 5e-4
"""

from __future__ import annotations

import argparse
import json
import math
import time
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
from retaim_train.sliced_muon import build_sliced_muon_param_groups, sliced_muon_coverage
from retaim_train.sliced_soap import SlicedSOAP
from retaim_train.train import (
    GLOBAL_GRAD_CLIP_NORM,
    V7_ADT_ENT_COEF,
    V7_BELIEF_STATIC_COEF,
    V7_HJI_CBF_COEF,
    V7_V_JUMP_COEF,
    Z_LOSS_COEF,
    _resolve_deck_spec,
    alloc_step_host_buf,
)

HL_VMIN = float(native.HL_VMIN)
HL_VMAX = float(native.HL_VMAX)
MODE_KL_COEF = 0.02


@dataclass
class DistillConfig:
    teacher: str | None = None
    out: str = "../checkpoints/pt_bw_d192_l4_v7_mini"
    decks: str | None = "decks/universal_v6.toml"
    mix_random: float = 0.05
    mutate_ratio: float = 0.15
    # Student architecture (all v7_locked toggles preserved)
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    r0_d_model: int = 128
    r0_n_heads: int = 4
    r0_n_layers: int = 2
    swiglu: bool = False
    # Rollout & DAgger
    num_envs: int = 1024
    rollout_steps: int = 64
    rounds: int = 10
    epochs: int = 3
    minibatch: int = 1024
    policy_temp: float = 1.0
    sample_temp: float = 1.0
    student_rollout_ratio: float = 0.25
    alpha_mc: float = 0.20
    # Optimization
    optimizer: str = "sliced-soap"  # "sliced-soap" | "adamw"
    soap_freq: int = 10
    lr: float = 5e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 1e-2
    ema_decay: float = 0.99
    vf_coef: float = 0.5
    belief_coef: float = 0.15
    aux_coef: float = 0.05
    precision: str = "bf16"  # "bf16" | "f16" | "f32"
    attn_backend: str = "efficient"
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


def _compute_mc_outcomes(
    actor_tn: torch.Tensor,   # [T, N] uint8 (0 or 1)
    done_tn: torch.Tensor,    # [T, N] uint8 (0 or 1)
    winner_tn: torch.Tensor,  # [T, N] uint8 (0, 1, or 255)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute backward finished-game Monte-Carlo outcomes `(z_mc, z_prob, mc_valid)`."""
    t_steps, n_envs = actor_tn.shape
    device = actor_tn.device
    z_mc = torch.zeros((t_steps, n_envs), device=device, dtype=torch.float32)
    z_prob = torch.full((t_steps, n_envs), 0.5, device=device, dtype=torch.float32)
    mc_valid = torch.zeros((t_steps, n_envs), device=device, dtype=torch.bool)

    ep_winner = torch.full((n_envs,), 255, device=device, dtype=torch.uint8)
    for t in range(t_steps - 1, -1, -1):
        d = done_tn[t] == 1
        ep_winner = torch.where(d, winner_tn[t], ep_winner)
        has_fin = ep_winner != 255
        if has_fin.any():
            act = actor_tn[t]
            z_t = torch.where(
                ep_winner == act,
                1.0,
                torch.where(ep_winner == (act ^ 1), -1.0, 0.0),
            )
            z_mc[t] = torch.where(has_fin, z_t, z_mc[t])
            z_prob[t] = torch.where(has_fin, 0.5 * (z_t + 1.0), z_prob[t])
            mc_valid[t] = has_fin
    return z_mc, z_prob.clamp(0.0, 1.0), mc_valid


def _masked_probs(log_probs: torch.Tensor, mask_bool: torch.Tensor, temp: float) -> torch.Tensor:
    logits = log_probs.float() if temp == 1.0 else (log_probs.float() / max(temp, 1e-6))
    logits = torch.where(mask_bool, logits, torch.full_like(logits, -1e9))
    probs = F.softmax(logits, dim=-1)
    probs = torch.where(mask_bool, probs, torch.zeros_like(probs))
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _sample_actions_from_probs(probs: torch.Tensor, temp: float) -> torch.Tensor:
    if temp <= 0.0:
        return torch.argmax(probs, dim=-1).to(torch.int32)
    if temp != 1.0:
        logits = torch.log(probs.clamp_min(1e-12)) / temp
        probs = F.softmax(logits, dim=-1)
    log_p = torch.log(probs.clamp_min(1e-12))
    u = torch.empty_like(log_p).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    return torch.argmax(log_p + gumbel, dim=-1).to(torch.int32)


def collect_distill_round(
    env: native.PyBatchEnv,
    teacher_net: RetaimNetV7,
    student_net: RetaimNetV7,
    root_buf: dict[str, torch.Tensor],
    root_ptrs: native.StepBufPtrs,
    cfg: DistillConfig,
    round_idx: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, torch.Tensor | None], dict[str, float]]:
    """Collect `[T * N]` online DAgger transitions labeled by the frozen `teacher_net`."""
    n_envs = cfg.num_envs
    t_steps = cfg.rollout_steps
    use_amp = amp_dtype is not None and device.type == "cuda"
    non_blocking = device.type == "cuda"
    store_dtype = (
        torch.bfloat16 if (amp_dtype == torch.bfloat16 and device.type == "cuda") else torch.float32
    )
    use_dagger = round_idx >= 2 and cfg.student_rollout_ratio > 0.0

    s_obs = torch.empty((t_steps, n_envs, ACTOR_OBS_DIM), device=device, dtype=store_dtype)
    s_priv = torch.empty((t_steps, n_envs, PRIVILEGED_DIM), device=device, dtype=store_dtype)
    s_tok = torch.empty((t_steps, n_envs, NUM_ENTITY_TOKENS), device=device, dtype=torch.int32)
    s_eq = torch.empty((t_steps, n_envs, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
    s_mask = torch.empty((t_steps, n_envs, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)

    s_t_pi = torch.empty((t_steps, n_envs, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    s_t_v_ora_probs = torch.empty((t_steps, n_envs, HL_NUM_BINS), device=device, dtype=torch.float32)
    s_t_pwin = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32)
    s_t_orawin = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32)
    s_t_eor_hp = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32)
    s_t_eor_ko = torch.empty((t_steps, n_envs, 2), device=device, dtype=torch.float32)
    s_t_char_surv = torch.empty((t_steps, n_envs, 6), device=device, dtype=torch.float32)

    has_t_hji = teacher_net.cfg.use_structured_heads
    has_t_vjump = teacher_net.cfg.use_structured_heads
    has_t_mode = teacher_net.cfg.use_adt_modes
    s_t_hji = (
        torch.empty((t_steps, n_envs, 8), device=device, dtype=torch.float32)
        if has_t_hji
        else None
    )
    s_t_vjump = (
        torch.empty((t_steps, n_envs), device=device, dtype=torch.float32) if has_t_vjump else None
    )
    s_t_mode = (
        torch.empty((t_steps, n_envs, teacher_net.cfg.adt_num_modes), device=device, dtype=torch.float32)
        if has_t_mode
        else None
    )

    s_actor = torch.empty((t_steps, n_envs), device=device, dtype=torch.uint8)
    s_done = torch.empty((t_steps, n_envs), device=device, dtype=torch.uint8)
    s_winner = torch.empty((t_steps, n_envs), device=device, dtype=torch.uint8)

    total_finished = 0
    student_steps = 0
    t0 = time.perf_counter()
    prev_training = student_net.training
    student_net.eval()

    try:
        for t in range(t_steps):
            r_obs = root_buf["obs"].to(device, non_blocking=non_blocking)
            r_priv = root_buf["priv"].to(device, non_blocking=non_blocking)
            r_tok = root_buf["tok"].to(device, non_blocking=non_blocking)
            r_eq = root_buf["eq"].to(device, non_blocking=non_blocking)
            r_mask = root_buf["mask"].to(device, non_blocking=non_blocking)
            r_actors = root_buf["next_actors"].to(device, non_blocking=non_blocking)
            mask_bool = r_mask > 0.5

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                t_out = teacher_net.forward_all(r_obs, r_tok, r_eq, r_priv, r_mask)
                s_lp = (
                    student_net.forward_policy(r_obs, r_tok, r_eq, r_mask)[0]
                    if use_dagger
                    else None
                )

            t_pi = _masked_probs(t_out.log_probs, mask_bool, cfg.policy_temp)
            t_v_ora_probs = F.softmax(t_out.v_oracle_logits.float(), dim=-1)
            t_pwin = torch.sigmoid(t_out.p_win_logit.float())
            t_orawin = torch.sigmoid(t_out.oracle_win_logit.float())

            s_obs[t] = r_obs.to(store_dtype)
            s_priv[t] = r_priv.to(store_dtype)
            s_tok[t] = r_tok
            s_eq[t] = r_eq
            s_mask[t] = r_mask
            s_t_pi[t] = t_pi
            s_t_v_ora_probs[t] = t_v_ora_probs
            s_t_pwin[t] = t_pwin
            s_t_orawin[t] = t_orawin
            s_t_eor_hp[t] = t_out.aux_eor_hp.float()
            s_t_eor_ko[t] = torch.sigmoid(t_out.aux_eor_ko.float())
            s_t_char_surv[t] = torch.sigmoid(t_out.aux_char_surv.float())
            if s_t_hji is not None and t_out.hji_cbf is not None:
                s_t_hji[t] = t_out.hji_cbf.float()
            if s_t_vjump is not None and t_out.v_jump is not None:
                s_t_vjump[t] = t_out.v_jump.float()
            if s_t_mode is not None and t_out.mode_probs is not None:
                s_t_mode[t] = t_out.mode_probs.float()
            s_actor[t] = r_actors

            # Sample execution actions: pure teacher in round 1, DAgger mix in round >= 2
            acts_t = _sample_actions_from_probs(t_pi, cfg.sample_temp)
            if use_dagger and s_lp is not None:
                s_pi_roll = _masked_probs(s_lp, mask_bool, 1.0)
                acts_s = _sample_actions_from_probs(s_pi_roll, cfg.sample_temp)
                pick_s = torch.rand((n_envs,), device=device) < cfg.student_rollout_ratio
                acts_exec = torch.where(pick_s, acts_s, acts_t)
                student_steps += int(pick_s.sum().item())
            else:
                acts_exec = acts_t

            root_buf["actions_in"].copy_(acts_exec.to(device="cpu", dtype=torch.int32))
            env.step_range_into_ptrs(0, n_envs, root_buf["actions_in"].data_ptr(), False, root_ptrs)

            step_done = root_buf["dones"].to(device, non_blocking=non_blocking)
            step_win = root_buf["winners"].to(device, non_blocking=non_blocking)
            s_done[t] = step_done
            s_winner[t] = step_win
            total_finished += int((step_done == 1).sum().item())
    finally:
        student_net.train(prev_training)

    # Blend soft teacher value targets with finished-game MC outcomes (truncated steps stay pure teacher)
    z_mc_tn, z_prob_tn, mc_valid_tn = _compute_mc_outcomes(s_actor, s_done, s_winner)
    total_n = t_steps * n_envs
    mc_valid_flat = mc_valid_tn.reshape(total_n)
    t_v_ora_flat = s_t_v_ora_probs.reshape(total_n, HL_NUM_BINS)
    t_pwin_flat = s_t_pwin.reshape(total_n)
    t_orawin_flat = s_t_orawin.reshape(total_n)

    if cfg.alpha_mc > 0.0 and bool(mc_valid_flat.any()):
        z_mc_hl = hl_gauss_targets_torch(z_mc_tn.reshape(total_n))
        z_prob_flat = z_prob_tn.reshape(total_n)
        a = cfg.alpha_mc
        hl_tgt = torch.where(
            mc_valid_flat.unsqueeze(1),
            (1.0 - a) * t_v_ora_flat + a * z_mc_hl,
            t_v_ora_flat,
        )
        pwin_tgt = torch.where(mc_valid_flat, (1.0 - a) * t_pwin_flat + a * z_prob_flat, t_pwin_flat)
        orawin_tgt = torch.where(
            mc_valid_flat, (1.0 - a) * t_orawin_flat + a * z_prob_flat, t_orawin_flat
        )
    else:
        hl_tgt = t_v_ora_flat
        pwin_tgt = t_pwin_flat
        orawin_tgt = t_orawin_flat

    batch: dict[str, torch.Tensor | None] = {
        "obs": s_obs.reshape(total_n, ACTOR_OBS_DIM),
        "priv": s_priv.reshape(total_n, PRIVILEGED_DIM),
        "tok": s_tok.reshape(total_n, NUM_ENTITY_TOKENS),
        "eq": s_eq.reshape(total_n, CHAR_EQUIP_SLOTS),
        "mask": s_mask.reshape(total_n, ACTION_SPACE_SIZE),
        "pi_teacher": s_t_pi.reshape(total_n, ACTION_SPACE_SIZE),
        "hl_tgt": hl_tgt.clamp_min(0.0),
        "pwin_tgt": pwin_tgt.clamp(0.0, 1.0),
        "orawin_tgt": orawin_tgt.clamp(0.0, 1.0),
        "t_eor_hp": s_t_eor_hp.reshape(total_n),
        "t_eor_ko": s_t_eor_ko.reshape(total_n, 2),
        "t_char_surv": s_t_char_surv.reshape(total_n, 6),
        "t_hji": s_t_hji.reshape(total_n, 8) if s_t_hji is not None else None,
        "t_vjump": s_t_vjump.reshape(total_n) if s_t_vjump is not None else None,
        "t_mode": (
            s_t_mode.reshape(total_n, teacher_net.cfg.adt_num_modes)
            if s_t_mode is not None
            else None
        ),
    }
    round_sec = time.perf_counter() - t0
    stats = {
        "round_sec": round_sec,
        "transitions": float(total_n),
        "finished_games": float(total_finished),
        "mc_grounded_frac": float(mc_valid_flat.float().mean().item()),
        "student_rollout_frac": float(student_steps) / max(float(total_n), 1.0),
    }
    return batch, stats


def build_distill_optimizers(
    model: RetaimNetV7, cfg: DistillConfig, device: torch.device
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
                )
            )
        if adam_groups:
            opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, fused=fused))
        cov = sliced_muon_coverage(model, muon_groups)
        print(
            f"[Distill] SlicedSOAP(freq={cfg.soap_freq}) coverage: "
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


def _set_cosine_lr(
    optimizers: list[torch.optim.Optimizer],
    base_lrs: list[list[float]],
    step: int,
    total_steps: int,
    min_lr_ratio: float,
) -> float:
    progress = min(1.0, max(0.0, float(step) / float(max(total_steps, 1))))
    mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    current_lr = 0.0
    for opt, lrs in zip(optimizers, base_lrs, strict=True):
        for pg, base_lr in zip(opt.param_groups, lrs, strict=True):
            pg["lr"] = base_lr * mult
            current_lr = pg["lr"]
    return current_lr


def compute_distill_loss(
    model: RetaimNetV7,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    priv: torch.Tensor,
    mask: torch.Tensor,
    pi_teacher: torch.Tensor,
    hl_tgt: torch.Tensor,
    pwin_tgt: torch.Tensor,
    orawin_tgt: torch.Tensor,
    t_eor_hp: torch.Tensor,
    t_eor_ko: torch.Tensor,
    t_char_surv: torch.Tensor,
    t_hji: torch.Tensor | None,
    t_vjump: torch.Tensor | None,
    t_mode: torch.Tensor | None,
    belief_col_w: torch.Tensor,
    *,
    vf_coef: float,
    belief_coef: float,
    aux_coef: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute full-head distillation loss aligning student `RetaimNetV7` to teacher + MC/belief truth."""
    use_amp = amp_dtype is not None and obs.is_cuda
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = model.forward_all(obs, tok, eq, priv, mask)

    lp = out.log_probs.float()
    m_bool = mask > 0.5
    zeros = torch.zeros_like(lp)

    # 1. Policy forward-KL: KL(pi_teacher || pi_student) + shift-invariant legal-logit z-loss
    lp_safe = torch.where(m_bool, lp, zeros)
    pi_safe = torch.where(m_bool, pi_teacher.float(), zeros)
    log_pi_t = torch.where(m_bool, torch.log(pi_safe.clamp_min(1e-12)), zeros)
    kl_pi = (pi_safe * (log_pi_t - lp_safe)).sum(dim=-1).mean()

    n_legal = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_legal_lp = lp_safe.sum(dim=1, keepdim=True) / n_legal
    centered_lp = (lp_safe - mean_legal_lp) * mask
    z_loss = ((centered_lp * centered_lp).sum(dim=1) / n_legal.squeeze(1)).mean()

    # 2. Value heads: HL-Gauss V_oracle + oracle_win_logit + p_win_logit
    v_log_probs = F.log_softmax(out.v_oracle_logits.float(), dim=1)
    v_hl_loss = -(hl_tgt.float() * v_log_probs).sum(dim=1).mean()
    orawin_loss = F.binary_cross_entropy_with_logits(out.oracle_win_logit.float(), orawin_tgt.float())
    pwin_loss = F.binary_cross_entropy_with_logits(out.p_win_logit.float(), pwin_tgt.float())
    v_loss = v_hl_loss + 0.5 * orawin_loss + pwin_loss

    # 3. Exact 3-part Belief Head loss against privileged ground truth
    priv_f32 = priv.float()
    h_32 = F.smooth_l1_loss(out.belief_pred.float()[:, :32], priv_f32[:, :32], beta=1.0, reduction="none")
    dice_bag_row = (h_32 * belief_col_w).sum(dim=1)
    bucket_row = F.binary_cross_entropy_with_logits(
        out.belief_pred.float()[:, 32:], priv_f32[:, 32:], reduction="none"
    ).mean(dim=1)
    belief_loss = (dice_bag_row + bucket_row).mean()

    # 4. EOR aux head distillation
    eor_hp_loss = F.smooth_l1_loss(out.aux_eor_hp.float(), t_eor_hp.float(), beta=1.0)
    eor_ko_loss = F.binary_cross_entropy_with_logits(out.aux_eor_ko.float(), t_eor_ko.float())
    char_surv_loss = F.binary_cross_entropy_with_logits(
        out.aux_char_surv.float(), t_char_surv.float()
    )
    aux_loss = eor_hp_loss + eor_ko_loss + char_surv_loss

    # 5. v7 structured heads
    v7_aux = torch.zeros((), device=obs.device, dtype=torch.float32)
    if out.belief_static is not None:
        bs_h32 = F.smooth_l1_loss(
            out.belief_static.float()[:, :32], priv_f32[:, :32], beta=1.0, reduction="none"
        )
        bs_dice = (bs_h32 * belief_col_w).sum(dim=1)
        bs_bkt = F.binary_cross_entropy_with_logits(
            out.belief_static.float()[:, 32:], priv_f32[:, 32:], reduction="none"
        ).mean(dim=1)
        v7_aux = v7_aux + V7_BELIEF_STATIC_COEF * (bs_dice + bs_bkt).mean()
    if out.hji_cbf is not None and t_hji is not None and out.hji_cbf.shape == t_hji.shape:
        v7_aux = v7_aux + V7_HJI_CBF_COEF * F.smooth_l1_loss(
            out.hji_cbf.float(), t_hji.float(), beta=1.0
        )
    if out.v_jump is not None and t_vjump is not None:
        v7_aux = v7_aux + V7_V_JUMP_COEF * (out.v_jump.float() - t_vjump.float()).square().mean()
    if out.mode_probs is not None:
        s_mp = out.mode_probs.float().clamp_min(1e-8)
        if t_mode is not None and s_mp.shape == t_mode.shape:
            t_mp = t_mode.float().clamp_min(1e-8)
            mode_kl = (t_mp * (torch.log(t_mp) - torch.log(s_mp))).sum(dim=-1).mean()
            v7_aux = v7_aux + MODE_KL_COEF * mode_kl
        v7_aux = v7_aux - V7_ADT_ENT_COEF * adt_mode_entropy(s_mp)

    total = (
        kl_pi
        + vf_coef * v_loss
        + belief_coef * belief_loss
        + aux_coef * aux_loss
        + v7_aux
        + Z_LOSS_COEF * z_loss
    )
    metrics = {
        "total": float(total.detach().item()),
        "kl_pi": float(kl_pi.detach().item()),
        "v_loss": float(v_loss.detach().item()),
        "belief": float(belief_loss.detach().item()),
        "aux": float(aux_loss.detach().item()),
        "v7_aux": float(v7_aux.detach().item()),
    }
    return total, metrics


def _update_ema_(ema_state: dict[str, torch.Tensor], model: RetaimNetV7, decay: float) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in ema_state and ema_state[k].is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                ema_state[k] = v.detach().float().clone()


def _count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def run_distill(cfg: DistillConfig) -> dict[str, Any]:
    if cfg.smoke:
        cfg.d_model = 32
        cfg.n_heads = 2
        cfg.n_layers = 2
        cfg.r0_d_model = 32
        cfg.r0_n_heads = 2
        cfg.r0_n_layers = 1
        cfg.num_envs = 8
        cfg.rollout_steps = 8
        cfg.rounds = 2
        cfg.epochs = 4
        cfg.minibatch = 32
        cfg.lr = 2e-3
        cfg.soap_freq = 2
        cfg.decks = None
        cfg.precision = "f32"
        cfg.attn_backend = "math"

    if not cfg.smoke and cfg.teacher is None:
        raise ValueError("--teacher is required unless --smoke is set")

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

    if cfg.teacher is not None:
        teacher_cfg = infer_v7_config_from_safetensors(cfg.teacher, attn_backend=attn_backend)
        teacher_sd = load_and_verify_safetensors_v7(cfg.teacher, teacher_cfg, device=device)
        teacher_net = RetaimNetV7(teacher_cfg).to(device).eval()
        teacher_net.load_state_dict(teacher_sd)
        print(
            f"[Distill] Loaded teacher {cfg.teacher} "
            f"(d={teacher_cfg.d_model} h={teacher_cfg.n_heads} L={teacher_cfg.n_layers} "
            f"r0={teacher_cfg.r0_d_model}, {_count_params(teacher_net):,} params)"
        )
    else:
        teacher_cfg = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=2,
            n_layers=2,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            r0_d_model=32,
            r0_n_heads=2,
            r0_n_layers=1,
            attn_backend=attn_backend,
        )
        teacher_net = RetaimNetV7(teacher_cfg).to(device).eval()
        print(
            f"[Distill] Smoke mode: synthetic teacher "
            f"(d={teacher_cfg.d_model} h={teacher_cfg.n_heads} L={teacher_cfg.n_layers}, "
            f"{_count_params(teacher_net):,} params)"
        )

    for p in teacher_net.parameters():
        p.requires_grad_(False)

    student_cfg = RetaimNetV7Config.v7_locked(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        use_relu_sq=not cfg.swiglu,
        ffn_mult=cfg.ffn_mult,
        actor_h3_blocks=cfg.actor_h3_blocks,
        critic_h3_blocks=cfg.critic_h3_blocks,
        r0_d_model=cfg.r0_d_model,
        r0_n_heads=cfg.r0_n_heads,
        r0_n_layers=cfg.r0_n_layers,
        id_dropout=0.0,
        attn_backend=attn_backend,
    )
    student_net = RetaimNetV7(student_cfg).to(device)
    print(
        f"[Distill] Initialized student RetaimNetV7(v7_locked d={student_cfg.d_model} "
        f"h={student_cfg.n_heads} L={student_cfg.n_layers} r0={student_cfg.r0_d_model} "
        f"r0_h={student_cfg.r0_n_heads} r0_L={student_cfg.r0_n_layers}, "
        f"{_count_params(student_net):,} params) on {device}"
    )

    ema_state = {k: v.detach().float().clone() for k, v in student_net.state_dict().items()}
    optimizers = build_distill_optimizers(student_net, cfg, device)
    base_lrs = [[float(pg["lr"]) for pg in opt.param_groups] for opt in optimizers]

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
    env.encode_all_into_ptrs(root_ptrs)

    out_stem = Path(cfg.out)
    out_model_path = (
        out_stem if out_stem.suffix == ".safetensors" else Path(f"{out_stem}.safetensors")
    )
    out_ema_path = out_model_path.with_name(f"{out_model_path.stem}.ema.safetensors")
    summary_path = out_model_path.with_suffix(".summary.json")

    transitions_per_round = cfg.num_envs * cfg.rollout_steps
    mb_per_epoch = max(1, math.ceil(transitions_per_round / min(cfg.minibatch, transitions_per_round)))
    total_opt_steps = max(1, cfg.rounds * cfg.epochs * mb_per_epoch)
    opt_step = 0

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for rnd in range(1, cfg.rounds + 1):
        batch, c_stats = collect_distill_round(
            env,
            teacher_net,
            student_net,
            root_buf,
            root_ptrs,
            cfg,
            rnd,
            device,
            amp_dtype,
        )

        obs_all = batch["obs"]
        priv_all = batch["priv"]
        tok_all = batch["tok"]
        eq_all = batch["eq"]
        mask_all = batch["mask"]
        pi_all = batch["pi_teacher"]
        hl_all = batch["hl_tgt"]
        pwin_all = batch["pwin_tgt"]
        orawin_all = batch["orawin_tgt"]
        eor_hp_all = batch["t_eor_hp"]
        eor_ko_all = batch["t_eor_ko"]
        char_surv_all = batch["t_char_surv"]
        hji_all = batch["t_hji"]
        vjump_all = batch["t_vjump"]
        mode_all = batch["t_mode"]
        assert (
            obs_all is not None
            and priv_all is not None
            and tok_all is not None
            and eq_all is not None
            and mask_all is not None
            and pi_all is not None
            and hl_all is not None
            and pwin_all is not None
            and orawin_all is not None
            and eor_hp_all is not None
            and eor_ko_all is not None
            and char_surv_all is not None
        )

        student_net.train()
        total_n = obs_all.shape[0]
        mb = min(cfg.minibatch, total_n)
        epoch_logs: list[dict[str, float]] = []
        last_lr = cfg.lr

        for _ep in range(cfg.epochs):
            perm = torch.randperm(total_n, device=device)
            ep_acc: dict[str, float] = {}
            n_steps = 0
            for start in range(0, total_n, mb):
                idx = perm[start : start + mb]
                last_lr = _set_cosine_lr(
                    optimizers, base_lrs, opt_step, total_opt_steps, cfg.min_lr_ratio
                )
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                loss, m = compute_distill_loss(
                    student_net,
                    obs_all[idx],
                    tok_all[idx],
                    eq_all[idx],
                    priv_all[idx],
                    mask_all[idx],
                    pi_all[idx],
                    hl_all[idx],
                    pwin_all[idx],
                    orawin_all[idx],
                    eor_hp_all[idx],
                    eor_ko_all[idx],
                    char_surv_all[idx],
                    hji_all[idx] if hji_all is not None else None,
                    vjump_all[idx] if vjump_all is not None else None,
                    mode_all[idx] if mode_all is not None else None,
                    belief_col_w,
                    vf_coef=cfg.vf_coef,
                    belief_coef=cfg.belief_coef,
                    aux_coef=cfg.aux_coef,
                    amp_dtype=amp_dtype,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student_net.parameters(), GLOBAL_GRAD_CLIP_NORM)
                for opt in optimizers:
                    opt.step()
                _update_ema_(ema_state, student_net, cfg.ema_decay)
                opt_step += 1
                for k_m, v_m in m.items():
                    ep_acc[k_m] = ep_acc.get(k_m, 0.0) + v_m
                n_steps += 1
            epoch_logs.append({k_m: v_m / max(n_steps, 1) for k_m, v_m in ep_acc.items()})

        first_ep = epoch_logs[0]
        last_ep = epoch_logs[-1]
        history.append(
            {
                "round": rnd,
                "lr": last_lr,
                "collect": c_stats,
                "epoch_first": first_ep,
                "epoch_last": last_ep,
            }
        )
        print(
            f"[Distill r={rnd:02d}/{cfg.rounds:02d}] "
            f"roll={c_stats['round_sec']:.2f}s "
            f"stu={c_stats['student_rollout_frac'] * 100:.0f}% "
            f"mc={c_stats['mc_grounded_frac'] * 100:.0f}% "
            f"lr={last_lr:.2e} | "
            f"loss {first_ep['total']:.4f}->{last_ep['total']:.4f} "
            f"(kl {first_ep['kl_pi']:.4f}->{last_ep['kl_pi']:.4f}, "
            f"v {last_ep['v_loss']:.4f}, bel {last_ep['belief']:.4f}, "
            f"aux {last_ep['aux']:.4f}, v7aux {last_ep['v7_aux']:.4f})"
        )

    export_safetensors_v7(student_net.state_dict(), out_model_path, student_cfg, dtype=torch.float32)
    export_safetensors_v7(ema_state, out_ema_path, student_cfg, dtype=torch.float32)
    load_and_verify_safetensors_v7(out_model_path, student_cfg, device="cpu")
    load_and_verify_safetensors_v7(out_ema_path, student_cfg, device="cpu")
    elapsed = time.perf_counter() - t_start
    print(
        f"[Distill] Done in {elapsed:.2f}s | exported & verified: "
        f"{out_model_path} & {out_ema_path}"
    )

    summary = {
        "config": asdict(cfg),
        "teacher_cfg": teacher_cfg.metadata_dict(),
        "student_cfg": student_cfg.metadata_dict(),
        "teacher_params": _count_params(teacher_net),
        "student_params": _count_params(student_net),
        "out_model": str(out_model_path),
        "out_ema": str(out_ema_path),
        "elapsed_sec": elapsed,
        "history": history,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> DistillConfig:
    p = argparse.ArgumentParser(
        description="Knowledge distillation trainer for v7.0-mini (RetaimNetV7 d=192 h=4 L=4)"
    )
    p.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="Path to frozen RetaimNetV7 teacher .safetensors (required unless --smoke)",
    )
    p.add_argument(
        "--out",
        "--save",
        dest="out",
        type=str,
        default="../checkpoints/pt_bw_d192_l4_v7_mini",
        help="Output checkpoint stem (.safetensors, .ema.safetensors, .summary.json)",
    )
    p.add_argument("--decks", type=str, default="decks/universal_v6.toml")
    p.add_argument("--mix-random", type=float, default=0.05)
    p.add_argument("--mutate-ratio", type=float, default=0.15)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--heads", dest="n_heads", type=int, default=4)
    p.add_argument("--layers", dest="n_layers", type=int, default=4)
    p.add_argument("--ffn-mult", type=int, default=2)
    p.add_argument("--actor-h3-blocks", type=int, default=0)
    p.add_argument("--critic-h3-blocks", type=int, default=1)
    p.add_argument("--r0-d-model", type=int, default=128)
    p.add_argument("--r0-heads", dest="r0_n_heads", type=int, default=4)
    p.add_argument("--r0-layers", dest="r0_n_layers", type=int, default=2)
    p.add_argument("--swiglu", action="store_true", help="Use SwiGLU instead of default ReLU^2")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--policy-temp", type=float, default=1.0)
    p.add_argument("--sample-temp", type=float, default=1.0)
    p.add_argument("--student-rollout-ratio", type=float, default=0.25)
    p.add_argument("--alpha-mc", type=float, default=0.20)
    p.add_argument("--optimizer", type=str, default="sliced-soap", choices=("sliced-soap", "adamw"))
    p.add_argument("--soap-freq", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--belief-coef", type=float, default=0.15)
    p.add_argument("--aux-coef", type=float, default=0.05)
    p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "f16", "f32"))
    p.add_argument(
        "--attn",
        dest="attn_backend",
        type=str,
        default="efficient",
        choices=("efficient", "sdpa", "flex", "math"),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast CPU verification with synthetic teacher (d=64) and tiny student (d=32)",
    )
    ns = p.parse_args(argv)
    return DistillConfig(**vars(ns))


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    run_distill(cfg)


if __name__ == "__main__":
    main()
