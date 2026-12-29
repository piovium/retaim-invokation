# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Knowledge distillation trainer for `FastLeaf-v9` / `FastLeaf-v10` (`RetaimNetV9`).

Optimized per Phase B Red-Team B1 audit:
- Default student: `d=128, h=2 (d_head=64), L=2, ffn_mult=2, use_relu_sq=True,
  use_gts_ir_net=False, use_block_attnres=False, use_full_bus96=True, use_adt_modes=True,
  use_r0_deck_compiler=False` (eliminates ~128 MiB Metal R0 cache and cold-particle misses
  on `d >= 2`, with zero new Metal/Burn shaders required).
- B1 double-`radial_soft_cap` fix: when teacher `id_emb_baked == true` and student applies
  `id_soft_cap_radius > 0`, applies `invert_radial_soft_cap` before copying `id_emb.weight`.
- B1 partial `r0_compiler` transfer: when `--r0-deck-compiler` is explicitly enabled on a
  narrower student, transfers ONLY shape-matched inner `d_m` encoder keys and NEVER copies
  the `d_out`-dependent output projections.
- Dual-schema safe: auto-detects `schema_version`, `privileged_dim`, and `use_v10_bus_tables`
  from `--teacher` metadata so the same script distills `FastLeaf-v9` and `FastLeaf-v10`.

Usage:
    # Fast local CPU smoke test (< 5s)
    cd train && uv run python scripts/distill_v9_fastleaf.py --smoke --out /tmp/v9_fl_smoke

    # Blackwell distillation from frozen v9_final_2c37634b (~4.19M transitions)
    cd train && uv run python scripts/distill_v9_fastleaf.py \
        --teacher ../checkpoints/v9_final_2c37634b.ema.safetensors \
        --out ../checkpoints/pt_bw_v9_fastleaf_d128_l2 \
        --decks decks/universal_v6.toml --sharp-decks decks/live_meta.toml --v9-curriculum \
        --num-envs 2048 --rollout-steps 64 --rounds 32 --epochs 2 --minibatch 2048 \
        --optimizer sliced-soap --soap-freq 10 --lr 5e-4 --attn hybrid --compile default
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
from retaim_train.cuda_arena import load_eval_net
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
)
from retaim_train.model_v7 import adt_mode_entropy
from retaim_train.model_v9 import (
    MY_DECK_SLOTS,
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
    invert_radial_soft_cap,
)
from retaim_train.sliced_muon import build_sliced_muon_param_groups, sliced_muon_coverage
from retaim_train.sliced_soap import SlicedSOAP
from retaim_train.train import (
    GLOBAL_GRAD_CLIP_NORM,
    Z_LOSS_COEF,
    _resolve_deck_toml_path,
    alloc_step_host_buf,
)

MODE_KL_COEF = 0.02
ADT_ENT_COEF = 0.005
BELIEF_STATIC_COEF = 0.05
# B1: strict inner-only `r0_compiler` keys (NEVER copy `d_out`-dependent output projections).
_R0_EXCLUDED_SUBSTRINGS = (
    "out_char_proj",
    "out_matchup_proj",
    "deck_out_proj",
    "deck_matchup_proj",
    "speed_proj",
)


@dataclass
class DistillV9Config:
    teacher: str | None = None
    out: str = "../checkpoints/pt_bw_v9_fastleaf_d128_l2"
    decks: str | None = "decks/universal_v6.toml"
    sharp_decks: str | None = None
    v9_curriculum: bool = False
    v9_slice_probs: tuple[float, float, float, float] = (0.35, 0.15, 0.35, 0.15)
    v9_sharp_mirror_prob: float = 0.15
    mix_random: float = 0.05
    mutate_ratio: float = 0.10
    # Student architecture (MMA-aligned d_head=64, r0_compiler OFF by default for FastLeaf)
    d_model: int = 128
    n_heads: int = 2
    n_layers: int = 2
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    use_full_bus96: bool = True
    use_adt_modes: bool = True
    use_r0_deck_compiler: bool = False
    swiglu: bool = False
    # Weight transfer
    init_shared_from_teacher: bool = True
    freeze_transferred_rounds: int = 1
    # Rollout & ramped DAgger
    num_envs: int = 2048
    rollout_steps: int = 64
    rounds: int = 32
    epochs: int = 2
    minibatch: int = 2048
    policy_temp: float = 1.0
    aux_temp: float = 2.0
    aux_temp_weight: float = 0.25
    sample_temp: float = 1.0
    student_rollout_ratio: float = 0.40
    teacher_belief_weight: float = 0.70
    # Optimization
    optimizer: str = "sliced-soap"
    soap_freq: int = 10
    lr: float = 5e-4
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.10
    weight_decay: float = 1e-2
    ema_decay: float = 0.99
    vf_coef: float = 0.5
    belief_coef: float = 0.15
    aux_coef: float = 0.05
    compile_mode: str = "default"
    precision: str = "bf16"
    attn_backend: str = "hybrid"
    seed: int = 42
    smoke: bool = False


def transfer_shared_teacher_weights_v9(
    student_net: RetaimNetV9,
    teacher_net: RetaimNetV9,
    *,
    teacher_id_emb_baked: bool,
) -> list[str]:
    """Safely transfer `id_emb` (inverting radial soft-cap if baked), `equip_slot_emb`,
    and shape-matched inner `r0_compiler` keys (excluding all `d_out`-dependent projections)."""
    teacher_params = dict(teacher_net.named_parameters())
    transferred: list[str] = []
    with torch.no_grad():
        for name, sp in student_net.named_parameters():
            tp = teacher_params.get(name)
            if tp is None or tp.shape != sp.shape:
                continue
            if name == "id_emb.weight":
                src = tp.float()
                if teacher_id_emb_baked and student_net.cfg.id_soft_cap_radius > 0.0:
                    src = invert_radial_soft_cap(src, student_net.cfg.id_soft_cap_radius)
                sp.copy_(src.to(device=sp.device, dtype=sp.dtype))
                transferred.append(name)
            elif name == "equip_slot_emb.weight" or (
                student_net.cfg.use_r0_deck_compiler
                and teacher_net.cfg.use_r0_deck_compiler
                and name.startswith("r0_compiler.")
                and not any(bad in name for bad in _R0_EXCLUDED_SUBSTRINGS)
            ):
                sp.copy_(tp.to(device=sp.device, dtype=sp.dtype))
                transferred.append(name)
    return transferred


def _masked_log_softmax_temp(
    logits: torch.Tensor, mask_bool: torch.Tensor, temp: float
) -> torch.Tensor:
    inv_t = 1.0 / max(float(temp), 1e-4)
    scaled = torch.where(mask_bool, logits.float() * inv_t, torch.full_like(logits.float(), -1e9))
    return F.log_softmax(scaled, dim=-1)


def _masked_probs(logits: torch.Tensor, mask_bool: torch.Tensor, temp: float) -> torch.Tensor:
    ls = _masked_log_softmax_temp(logits, mask_bool, temp)
    p = torch.where(mask_bool, torch.exp(ls), torch.zeros_like(ls))
    return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _sample_actions_from_probs(
    probs: torch.Tensor, mask_bool: torch.Tensor, temp: float
) -> torch.Tensor:
    if temp <= 1e-3:
        masked = torch.where(mask_bool, probs, torch.full_like(probs, -1.0))
        return masked.argmax(dim=-1)
    log_p = torch.where(mask_bool, probs.clamp_min(1e-12).log() / temp, torch.full_like(probs, -1e9))
    g = -torch.empty_like(log_p).exponential_().clamp_min(1e-12).log()
    scores = torch.where(mask_bool, log_p + g, torch.full_like(log_p, -1e9))
    return scores.argmax(dim=-1)


def _binary_kl_with_logits(logits: torch.Tensor, target_p: torch.Tensor) -> torch.Tensor:
    p = target_p.float().clamp(1e-6, 1.0 - 1e-6)
    bce = F.binary_cross_entropy_with_logits(logits.float(), p, reduction="none")
    neg_h = p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)
    return (bce + neg_h).clamp_min(0.0).mean()


def _hinton_policy_kl(
    t_lp: torch.Tensor, s_lp: torch.Tensor, mask_bool: torch.Tensor, temp: float
) -> torch.Tensor:
    t_ls = _masked_log_softmax_temp(t_lp, mask_bool, temp)
    s_ls = _masked_log_softmax_temp(s_lp, mask_bool, temp)
    t_p = torch.where(mask_bool, torch.exp(t_ls), torch.zeros_like(t_ls))
    return (temp * temp) * (t_p * (t_ls - s_ls)).sum(dim=-1).mean()


def _build_student_cfg(teacher_cfg: RetaimNetV9Config, cfg: DistillV9Config) -> RetaimNetV9Config:
    return RetaimNetV9Config(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        use_relu_sq=not cfg.swiglu,
        ffn_mult=cfg.ffn_mult,
        actor_h3_blocks=cfg.actor_h3_blocks,
        critic_h3_blocks=cfg.critic_h3_blocks,
        attn_backend=cfg.attn_backend,
        use_gts_ir_net=False,
        use_block_attnres=False,
        use_full_bus96=cfg.use_full_bus96,
        use_r0_deck_compiler=cfg.use_r0_deck_compiler,
        use_adt_modes=cfg.use_adt_modes,
        bus_channels=teacher_cfg.bus_channels,
        r0_d_model=teacher_cfg.r0_d_model,
        r0_n_heads=teacher_cfg.r0_n_heads,
        r0_n_layers=teacher_cfg.r0_n_layers,
        adt_num_modes=teacher_cfg.adt_num_modes,
        id_soft_cap_radius=teacher_cfg.id_soft_cap_radius,
        use_critic_opp_hand=False,
        schema_version=teacher_cfg.schema_version,
        privileged_dim=teacher_cfg.privileged_dim,
        use_v10_bus_tables=teacher_cfg.use_v10_bus_tables,
    )


def _build_optimizers(
    model: RetaimNetV9, cfg: DistillV9Config, device: torch.device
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
            f"[DistillV9] SlicedSOAP(freq={cfg.soap_freq}) coverage: "
            f"{cov['muon_params']:,}/{cov['total_params']:,} ({cov['coverage_frac'] * 100:.1f}%)"
        )
        return opts
    decay = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and p.ndim >= 2 and "emb" not in n.lower() and "norm" not in n.lower() and "bias" not in n.lower()
    ]
    nodecay = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not (p.ndim >= 2 and "emb" not in n.lower() and "norm" not in n.lower() and "bias" not in n.lower())
    ]
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": cfg.weight_decay})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    return [torch.optim.AdamW(groups, lr=cfg.lr, fused=fused)]


def _set_lr(
    opts: list[torch.optim.Optimizer],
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
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    cur = 0.0
    for opt, lrs in zip(opts, base_lrs, strict=True):
        for pg, blr in zip(opt.param_groups, lrs, strict=True):
            pg["lr"] = blr * mult
            cur = pg["lr"]
    return cur


def _collect_round(
    env: native.PyBatchEnv,
    teacher: RetaimNetV9,
    student: RetaimNetV9,
    cfg: DistillV9Config,
    root_buf: dict[str, torch.Tensor],
    root_ptrs: native.StepBufPtrs,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    dagger_ratio: float,
) -> tuple[dict[str, torch.Tensor | None], dict[str, float]]:
    t0 = time.perf_counter()
    n = cfg.num_envs
    t_steps = cfg.rollout_steps
    pdim = teacher.cfg.privileged_dim
    use_cuda = device.type == "cuda"
    store_dtype = torch.bfloat16 if (amp_dtype == torch.bfloat16 and use_cuda) else torch.float32
    use_r0_s = student.cfg.use_r0_deck_compiler

    s_obs = torch.empty((t_steps, n, ACTOR_OBS_DIM), device=device, dtype=store_dtype)
    s_priv = torch.empty((t_steps, n, pdim), device=device, dtype=store_dtype)
    s_tok = torch.empty((t_steps, n, NUM_ENTITY_TOKENS), device=device, dtype=torch.int32)
    s_eq = torch.empty((t_steps, n, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
    s_md = torch.empty((t_steps, n, MY_DECK_SLOTS), device=device, dtype=torch.int32)
    s_mask = torch.empty((t_steps, n, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    s_t_lp = torch.empty((t_steps, n, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    s_t_hl = torch.empty((t_steps, n, HL_NUM_BINS), device=device, dtype=torch.float32)
    s_t_pwin = torch.empty((t_steps, n), device=device, dtype=torch.float32)
    s_t_orawin = torch.empty((t_steps, n), device=device, dtype=torch.float32)
    s_t_bel = torch.empty((t_steps, n, pdim), device=device, dtype=store_dtype)
    s_t_bel_st = torch.empty((t_steps, n, pdim), device=device, dtype=store_dtype)
    s_t_eor_hp = torch.empty((t_steps, n), device=device, dtype=torch.float32)
    s_t_eor_ko = torch.empty((t_steps, n, 2), device=device, dtype=torch.float32)
    s_t_surv = torch.empty((t_steps, n, 6), device=device, dtype=torch.float32)
    s_t_nrs = torch.empty((t_steps, n, 8), device=device, dtype=torch.float32)
    s_t_mode = (
        torch.empty((t_steps, n, teacher.cfg.adt_num_modes), device=device, dtype=torch.float32)
        if teacher.cfg.use_adt_modes
        else None
    )

    student_steps = 0
    finished_games = 0
    prev_tr = student.training
    student.eval()
    try:
        with torch.no_grad():
            for t in range(t_steps):
                env.encode_all_into_ptrs(root_ptrs)
                r_obs = root_buf["obs"].to(device=device, dtype=store_dtype, non_blocking=use_cuda)
                r_priv = root_buf["priv"].to(device=device, dtype=store_dtype, non_blocking=use_cuda)
                r_tok = root_buf["tok"].to(device=device, non_blocking=use_cuda)
                r_eq = root_buf["eq"].to(device=device, non_blocking=use_cuda)
                r_md = root_buf["my_deck"].to(device=device, non_blocking=use_cuda)
                r_msk = root_buf["mask"].to(device=device, non_blocking=use_cuda)
                mask_bool = r_msk > 0.5

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None and use_cuda)):
                    t_out = teacher.forward_all(
                        r_obs, r_tok, r_eq, r_priv, r_msk, my_deck_ids=r_md, include_r0_heads=False
                    )
                    s_lp = (
                        student.forward_policy(
                            r_obs,
                            r_tok,
                            r_eq,
                            r_msk,
                            my_deck_ids=(r_md if use_r0_s else None),
                            allow_empty_deck=True,
                        )[0]
                        if dagger_ratio > 0.0
                        else None
                    )

                t_lp = torch.where(mask_bool, t_out.log_probs.float(), torch.full_like(t_out.log_probs.float(), -1e9))
                t_hl_p = F.softmax(t_out.v_oracle_logits.float(), dim=-1)
                t_pwin = torch.sigmoid(t_out.p_win_logit.float())
                t_orawin = torch.sigmoid(t_out.oracle_win_logit.float())
                t_bel = torch.cat([t_out.belief_pred.float()[:, :32], torch.sigmoid(t_out.belief_pred.float()[:, 32:])], dim=-1)

                s_obs[t] = r_obs
                s_priv[t] = r_priv
                s_tok[t] = r_tok
                s_eq[t] = r_eq
                s_md[t] = r_md
                s_mask[t] = r_msk
                s_t_lp[t] = t_lp
                s_t_hl[t] = t_hl_p
                s_t_pwin[t] = t_pwin
                s_t_orawin[t] = t_orawin
                s_t_bel[t] = t_bel.to(store_dtype)
                if t_out.belief_static is not None:
                    t_bs = torch.cat(
                        [t_out.belief_static.float()[:, :32], torch.sigmoid(t_out.belief_static.float()[:, 32:])],
                        dim=-1,
                    )
                    s_t_bel_st[t] = t_bs.to(store_dtype)
                else:
                    s_t_bel_st[t].zero_()
                s_t_eor_hp[t] = t_out.aux_eor_hp.float()
                s_t_eor_ko[t] = torch.sigmoid(t_out.aux_eor_ko.float())
                s_t_surv[t] = torch.sigmoid(t_out.aux_char_surv.float())
                s_t_nrs[t] = t_out.nrs_pred.float()
                if s_t_mode is not None and t_out.mode_probs is not None:
                    s_t_mode[t] = t_out.mode_probs.float()

                t_pi = _masked_probs(t_lp, mask_bool, 1.0)
                acts_t = _sample_actions_from_probs(t_pi, mask_bool, cfg.sample_temp)
                if dagger_ratio > 0.0 and s_lp is not None:
                    s_pi = _masked_probs(s_lp, mask_bool, 1.0)
                    acts_s = _sample_actions_from_probs(s_pi, mask_bool, cfg.sample_temp)
                    pick_s = torch.rand((n,), device=device) < dagger_ratio
                    acts = torch.where(pick_s, acts_s, acts_t)
                    student_steps += int(pick_s.sum().item())
                else:
                    acts = acts_t
                root_buf["actions_in"].copy_(acts.to(device="cpu", dtype=torch.int32))
                env.step_range_into_ptrs(0, n, root_buf["actions_in"].data_ptr(), False, root_ptrs)
                finished_games += int((root_buf["dones"] == 1).sum().item())
    finally:
        student.train(prev_tr)

    total_n = t_steps * n
    return (
        {
            "obs": s_obs.reshape(total_n, ACTOR_OBS_DIM),
            "priv": s_priv.reshape(total_n, pdim),
            "tok": s_tok.reshape(total_n, NUM_ENTITY_TOKENS),
            "eq": s_eq.reshape(total_n, CHAR_EQUIP_SLOTS),
            "md": s_md.reshape(total_n, MY_DECK_SLOTS),
            "mask": s_mask.reshape(total_n, ACTION_SPACE_SIZE),
            "t_lp": s_t_lp.reshape(total_n, ACTION_SPACE_SIZE),
            "hl_tgt": s_t_hl.reshape(total_n, HL_NUM_BINS),
            "pwin_tgt": s_t_pwin.reshape(total_n),
            "orawin_tgt": s_t_orawin.reshape(total_n),
            "t_bel": s_t_bel.reshape(total_n, pdim),
            "t_bel_st": s_t_bel_st.reshape(total_n, pdim),
            "t_eor_hp": s_t_eor_hp.reshape(total_n),
            "t_eor_ko": s_t_eor_ko.reshape(total_n, 2),
            "t_surv": s_t_surv.reshape(total_n, 6),
            "t_nrs": s_t_nrs.reshape(total_n, 8),
            "t_mode": s_t_mode.reshape(total_n, teacher.cfg.adt_num_modes) if s_t_mode is not None else None,
        },
        {
            "round_sec": time.perf_counter() - t0,
            "transitions": float(total_n),
            "finished_games": float(finished_games),
            "dagger_target": dagger_ratio,
            "student_rollout_frac": float(student_steps) / max(1.0, float(total_n)),
        },
    )


def _compute_loss(
    student: RetaimNetV9,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    md: torch.Tensor | None,
    priv: torch.Tensor,
    mask: torch.Tensor,
    t_lp: torch.Tensor,
    hl_tgt: torch.Tensor,
    pwin_tgt: torch.Tensor,
    orawin_tgt: torch.Tensor,
    t_bel: torch.Tensor,
    t_bel_st: torch.Tensor,
    t_eor_hp: torch.Tensor,
    t_eor_ko: torch.Tensor,
    t_surv: torch.Tensor,
    t_nrs: torch.Tensor,
    t_mode: torch.Tensor | None,
    bel_col_w: torch.Tensor,
    cfg: DistillV9Config,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    use_amp = amp_dtype is not None and obs.is_cuda
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = student.forward_all(
            obs,
            tok,
            eq,
            priv,
            mask,
            my_deck_ids=md,
            allow_empty_deck=True,
            include_r0_heads=False,
        )

    m_bool = mask > 0.5
    lp = out.log_probs.float()
    kl_pi = _hinton_policy_kl(t_lp, lp, m_bool, cfg.policy_temp)
    if cfg.aux_temp_weight > 0.0 and cfg.aux_temp > 1.0 and abs(cfg.aux_temp - cfg.policy_temp) > 1e-4:
        kl_aux = _hinton_policy_kl(t_lp, lp, m_bool, cfg.aux_temp)
        pi_loss = (1.0 - cfg.aux_temp_weight) * kl_pi + cfg.aux_temp_weight * kl_aux
    else:
        pi_loss = kl_pi
    z_loss = Z_LOSS_COEF * torch.where(m_bool, lp.square(), torch.zeros_like(lp)).sum(dim=-1).mean()

    hl_ls = F.log_softmax(out.v_oracle_logits.float(), dim=-1)
    hp = hl_tgt.float().clamp_min(1e-8)
    hl_kl = (hp * (torch.log(hp) - hl_ls)).sum(dim=-1).clamp_min(0.0).mean()
    pwin_kl = _binary_kl_with_logits(out.p_win_logit, pwin_tgt)
    orawin_kl = _binary_kl_with_logits(out.oracle_win_logit, orawin_tgt)
    val_loss = 0.25 * hl_kl + 0.50 * orawin_kl + 1.00 * pwin_kl

    wb = cfg.teacher_belief_weight
    priv_f = priv.float()
    b_tgt = wb * t_bel.float() + (1.0 - wb) * priv_f
    b_cont = (F.smooth_l1_loss(out.belief_pred[:, :32], b_tgt[:, :32], beta=1.0, reduction="none") * bel_col_w).sum(dim=1).mean()
    b_bin = F.binary_cross_entropy_with_logits(out.belief_pred[:, 32:], b_tgt[:, 32:].clamp(0.0, 1.0))
    bel_loss = b_cont + b_bin
    if out.belief_static is not None:
        bs_tgt = wb * t_bel_st.float() + (1.0 - wb) * priv_f
        bs_c = (F.smooth_l1_loss(out.belief_static[:, :32], bs_tgt[:, :32], beta=1.0, reduction="none") * bel_col_w).sum(dim=1).mean()
        bs_b = F.binary_cross_entropy_with_logits(out.belief_static[:, 32:], bs_tgt[:, 32:].clamp(0.0, 1.0))
        bel_loss = bel_loss + BELIEF_STATIC_COEF * (bs_c + bs_b)

    aux_loss = (
        F.smooth_l1_loss(out.aux_eor_hp, t_eor_hp.float(), beta=1.0)
        + F.binary_cross_entropy_with_logits(out.aux_eor_ko, t_eor_ko.float().clamp(0.0, 1.0))
        + F.binary_cross_entropy_with_logits(out.aux_char_surv, t_surv.float().clamp(0.0, 1.0))
        + F.smooth_l1_loss(out.nrs_pred, t_nrs.float(), beta=1.0)
    )

    mode_loss = lp.new_zeros(())
    if out.mode_probs is not None:
        mode_loss = mode_loss - ADT_ENT_COEF * adt_mode_entropy(out.mode_probs)
        if t_mode is not None:
            tm = t_mode.float().clamp_min(1e-6)
            tm = tm / tm.sum(dim=-1, keepdim=True)
            sm = out.mode_probs.float().clamp_min(1e-6)
            mode_loss = mode_loss + MODE_KL_COEF * (tm * (torch.log(tm) - torch.log(sm))).sum(dim=-1).mean()

    total = pi_loss + z_loss + cfg.vf_coef * val_loss + cfg.belief_coef * bel_loss + cfg.aux_coef * aux_loss + mode_loss
    return total, {
        "loss": float(total.detach().item()),
        "kl_pi": float(kl_pi.detach().item()),
        "pwin_kl": float(pwin_kl.detach().item()),
        "hl_kl": float(hl_kl.detach().item()),
        "bel": float(bel_loss.detach().item()),
    }


def run_distill(cfg: DistillV9Config) -> Path:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and cfg.precision.lower() in ("bf16", "bfloat16"))
        else (torch.float16 if (use_cuda and cfg.precision.lower() in ("f16", "fp16")) else None)
    )

    if cfg.smoke:
        cfg.num_envs = 8
        cfg.rollout_steps = 8
        cfg.rounds = 2
        cfg.epochs = 1
        cfg.minibatch = 32
        cfg.compile_mode = "none"
        cfg.attn_backend = "math"
        cfg.optimizer = "adamw"
        cfg.d_model = 64
        cfg.n_heads = 2
        cfg.n_layers = 2
        if cfg.teacher is None:
            teacher_cfg = RetaimNetV9Config.v9_base(
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                use_gts_ir_net=False,
                use_block_attnres=False,
            )
            teacher = RetaimNetV9(teacher_cfg).to(device).eval()
            teacher_id_baked = False
        else:
            t_net, _ = load_eval_net(cfg.teacher, device, attn_backend=cfg.attn_backend)
            assert isinstance(t_net, RetaimNetV9)
            teacher = t_net.eval()
            teacher_cfg = teacher.cfg
            teacher_id_baked = teacher._id_emb_baked
    else:
        if not cfg.teacher:
            raise ValueError("--teacher is required unless --smoke is set")
        with safe_open(cfg.teacher, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
        t_net, _ = load_eval_net(cfg.teacher, device, attn_backend=cfg.attn_backend)
        if not isinstance(t_net, RetaimNetV9):
            raise TypeError(f"Expected RetaimNetV9 teacher, got {type(t_net).__name__}")
        teacher = t_net.eval()
        teacher_cfg = teacher.cfg
        teacher_id_baked = meta.get("id_emb_baked") == "true"

    for p in teacher.parameters():
        p.requires_grad_(False)

    student_cfg = _build_student_cfg(teacher_cfg, cfg)
    student = RetaimNetV9(student_cfg).to(device)
    transferred: list[str] = []
    if cfg.init_shared_from_teacher:
        transferred = transfer_shared_teacher_weights_v9(
            student, teacher, teacher_id_emb_baked=teacher_id_baked
        )
        print(
            f"[DistillV9] Transferred {len(transferred)} tensor(s) from teacher "
            f"(teacher_id_baked={teacher_id_baked}, r0_student={student_cfg.use_r0_deck_compiler})"
        )

    student_exec: Any = student
    if cfg.compile_mode != "none" and use_cuda:
        student_exec = torch.compile(student, mode=cfg.compile_mode)
    ema_params = [p.detach().float().clone() for p in student.parameters()]
    opts = _build_optimizers(student, cfg, device)
    base_lrs = [[pg["lr"] for pg in opt.param_groups] for opt in opts]
    n_round_rows = cfg.num_envs * cfg.rollout_steps
    mb_eff = max(1, min(cfg.minibatch, n_round_rows))
    steps_per_round = max(1, (n_round_rows // mb_eff) * cfg.epochs)
    total_steps = max(1, cfg.rounds * steps_per_round)
    warmup_steps = int(total_steps * cfg.warmup_frac)

    decks_spec = str(_resolve_deck_toml_path(cfg.decks)) if cfg.decks else None
    env = native.PyBatchEnv(
        cfg.num_envs,
        cfg.seed,
        0.0,
        decks_spec,
        cfg.mix_random,
        cfg.mutate_ratio,
        None,
        0.0,
        1.0,
        teacher_cfg.schema_version,
    )
    if cfg.v9_curriculum:
        sharp_spec = str(_resolve_deck_toml_path(cfg.sharp_decks)) if cfg.sharp_decks else None
        env.configure_v9_curriculum(sharp_spec, list(cfg.v9_slice_probs), float(cfg.v9_sharp_mirror_prob))

    root_buf, root_ptrs = alloc_step_host_buf(
        cfg.num_envs,
        is_bf16=(amp_dtype == torch.bfloat16 and use_cuda),
        pin=use_cuda,
        priv_dim=teacher_cfg.privileged_dim,
    )
    bel_col_w = torch.zeros((1, 32), device=device, dtype=torch.float32)
    bel_col_w[:, :8] = 1.0 / 8.0
    bel_col_w[:, 8:] = 1.0 / 24.0

    out_path = Path(cfg.out)
    stem = out_path.with_suffix("") if out_path.suffix == ".safetensors" else out_path
    stem.parent.mkdir(parents=True, exist_ok=True)
    global_step = 0
    total_trans = 0
    use_r0_s = student_cfg.use_r0_deck_compiler

    for rnd in range(cfg.rounds):
        # Optional freeze of transferred params during early rounds
        if transferred and cfg.freeze_transferred_rounds > 0:
            freeze_now = rnd < cfg.freeze_transferred_rounds
            tset = set(transferred)
            for name, p in student.named_parameters():
                if name in tset:
                    p.requires_grad_(not freeze_now)

        dagger = (
            cfg.student_rollout_ratio * float(rnd) / max(1.0, float(cfg.rounds - 1))
            if cfg.rounds > 1
            else 0.0
        )
        batch, rstats = _collect_round(
            env, teacher, student_exec, cfg, root_buf, root_ptrs, device, amp_dtype, dagger
        )
        total_trans += int(rstats["transitions"])
        n_rows = int(rstats["transitions"])
        mb = min(cfg.minibatch, n_rows)
        student.train()
        agg = {"loss": 0.0, "kl_pi": 0.0, "pwin_kl": 0.0, "hl_kl": 0.0, "bel": 0.0}
        n_mb = 0
        for _ep in range(cfg.epochs):
            perm = torch.randperm(n_rows, device=device)
            for start in range(0, n_rows - mb + 1, mb):
                idx = perm[start : start + mb]
                cur_lr = _set_lr(opts, base_lrs, global_step, total_steps, warmup_steps, cfg.min_lr_ratio)
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                loss, m = _compute_loss(
                    student_exec,
                    batch["obs"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["tok"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["eq"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["md"].index_select(0, idx) if use_r0_s else None,  # type: ignore[union-attr]
                    batch["priv"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["mask"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_lp"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["hl_tgt"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["pwin_tgt"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["orawin_tgt"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_bel"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_bel_st"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_eor_hp"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_eor_ko"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_surv"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_nrs"].index_select(0, idx),  # type: ignore[union-attr]
                    batch["t_mode"].index_select(0, idx) if batch["t_mode"] is not None else None,
                    bel_col_w,
                    cfg,
                    amp_dtype,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), GLOBAL_GRAD_CLIP_NORM)
                for opt in opts:
                    opt.step()
                with torch.no_grad():
                    d = cfg.ema_decay
                    for ep, p in zip(ema_params, student.parameters()):
                        ep.mul_(d).add_(p.detach().float(), alpha=1.0 - d)
                for k, v in m.items():
                    agg[k] += v
                n_mb += 1
                global_step += 1

        denom = max(1, n_mb)
        print(
            f"[DistillV9 r={rnd + 1:02d}/{cfg.rounds}] trans={total_trans:,} "
            f"loss={agg['loss']/denom:.4f} kl_pi={agg['kl_pi']/denom:.4f} "
            f"pwin_kl={agg['pwin_kl']/denom:.4f} hl_kl={agg['hl_kl']/denom:.4f} "
            f"bel={agg['bel']/denom:.4f} dagger={rstats['student_rollout_frac']:.2f} "
            f"lr={cur_lr:.2e} t={rstats['round_sec']:.1f}s"
        )

    raw_ckpt = Path(f"{stem}.safetensors")
    ema_ckpt = Path(f"{stem}.ema.safetensors")
    export_safetensors_v9(student, raw_ckpt, student_cfg, bake_serving=True)

    ema_sd = {k: v for k, v in student.state_dict().items()}
    for (name, _p), ep in zip(student.named_parameters(), ema_params):
        ema_sd[name] = ep.detach().cpu().float()
    # `export_safetensors_v9` applies `radial_soft_cap` once when given a dict (`already_baked=False`).
    export_safetensors_v9(ema_sd, ema_ckpt, student_cfg, bake_serving=True)

    meta_out: dict[str, Any] = {
        "cfg": asdict(cfg),
        "teacher_schema_version": teacher_cfg.schema_version,
        "teacher_privileged_dim": teacher_cfg.privileged_dim,
        "teacher_use_v10_bus_tables": bool(teacher_cfg.use_v10_bus_tables),
        "id_emb_baked": True,
        "student_use_r0_deck_compiler": student_cfg.use_r0_deck_compiler,
        "transferred_keys": transferred,
        "total_transitions": total_trans,
    }
    Path(f"{stem}.distill_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[DistillV9] Saved {raw_ckpt} and {ema_ckpt}")
    return ema_ckpt


def _parse_slice_probs(raw: str) -> tuple[float, float, float, float]:
    vals = tuple(float(x.strip()) for x in raw.split(","))
    if len(vals) != 4:
        raise ValueError(f"--v9-slice-probs expects 4 floats, got {raw!r}")
    return vals  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill FastLeaf-v9/v10 from frozen RetaimNetV9 teacher")
    parser.add_argument("--teacher", type=str, default=None)
    parser.add_argument("--out", type=str, default="../checkpoints/pt_bw_v9_fastleaf_d128_l2")
    parser.add_argument("--decks", type=str, default="decks/universal_v6.toml")
    parser.add_argument("--sharp-decks", type=str, default=None)
    parser.add_argument("--v9-curriculum", action="store_true")
    parser.add_argument("--v9-slice-probs", type=str, default="0.35,0.15,0.35,0.15")
    parser.add_argument("--v9-sharp-mirror-prob", type=float, default=0.15)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--ffn-mult", type=int, default=2)
    parser.add_argument("--full-bus96", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--adt-modes", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--r0-deck-compiler", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--optimizer", choices=["sliced-soap", "adamw"], default="sliced-soap")
    parser.add_argument("--soap-freq", type=int, default=10)
    parser.add_argument("--compile", dest="compile_mode", choices=["none", "default"], default="default")
    parser.add_argument("--precision", choices=["bf16", "f16", "f32"], default="bf16")
    parser.add_argument("--attn", choices=["hybrid", "efficient", "sdpa", "math"], default="hybrid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = DistillV9Config(
        teacher=args.teacher,
        out=args.out,
        decks=args.decks,
        sharp_decks=args.sharp_decks,
        v9_curriculum=args.v9_curriculum,
        v9_slice_probs=_parse_slice_probs(args.v9_slice_probs),
        v9_sharp_mirror_prob=args.v9_sharp_mirror_prob,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        ffn_mult=args.ffn_mult,
        use_full_bus96=bool(args.full_bus96),
        use_adt_modes=bool(args.adt_modes),
        use_r0_deck_compiler=bool(args.r0_deck_compiler),
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        rounds=args.rounds,
        epochs=args.epochs,
        minibatch=args.minibatch,
        lr=args.lr,
        optimizer=args.optimizer,
        soap_freq=args.soap_freq,
        compile_mode=args.compile_mode,
        precision=args.precision,
        attn_backend=args.attn,
        seed=args.seed,
        smoke=args.smoke,
    )
    run_distill(cfg)


if __name__ == "__main__":
    main()
