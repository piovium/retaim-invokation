# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tier C Offline ExIt Architecture Bake-Off (`C0_v6_L4`, `C0_v6_iso`, `C1..C4`).

Measures both In-Distribution tactical accuracy AND Strict Zero-Shot 20%-Held-Out-Character
generalization on identical teacher-labeled self-play datasets at matched compute.

Usage:
    # Fast local CPU smoke verification (<10s)
    cd train && uv run python scripts/tier_c_bakeoff.py --smoke

    # Full Blackwell GPU bake-off (~20 min, < SGD 3)
    cd train && uv run python scripts/tier_c_bakeoff.py \
        --teacher ../checkpoints/pt_bw_d384_l6_v6_final.ema.safetensors \
        --bus-bin ../runs/gts_bus_tables_v7.bin \
        --decks ../decks/universal_v6.toml \
        --train-samples 300000 --val-samples 40000 --zs-samples 40000 \
        --epochs 3 --batch-size 1024 --d-model 256 --heads 4 --layers 4 \
        --out ../runs/tier_c_bakeoff_report.json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from retaim_train import _retaim_native as native
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
    VOCAB_SIZE,
    RetaimNet,
    RetaimNetConfig,
    load_and_verify_safetensors,
)
from retaim_train.model_v7 import (
    BUS_CHANNELS,
    RetaimNetV7,
    RetaimNetV7Config,
    adt_mode_entropy,
    expectile_loss,
)


@dataclass
class SplitDataset:
    obs: torch.Tensor  # [N, ACTOR_OBS_DIM] fp16
    priv: torch.Tensor  # [N, PRIVILEGED_DIM] fp16
    tok: torch.Tensor  # [N, NUM_ENTITY_TOKENS] int32
    eq: torch.Tensor  # [N, CHAR_EQUIP_SLOTS] int32
    mask: torch.Tensor  # [N, ACTION_SPACE_SIZE] fp16
    teacher_lp: torch.Tensor  # [N, ACTION_SPACE_SIZE] fp16
    teacher_v: torch.Tensor  # [N] fp32 in [-1, 1]
    z_mc: torch.Tensor  # [N] fp32 in {0.0, 0.5, 1.0}
    v_jump: torch.Tensor  # [N] fp32
    hji_target: torch.Tensor  # [N, 8] fp32


@dataclass
class EvalStats:
    pi_kl: float
    pi_top1: float
    pwin_brier: float
    v_mae: float
    belief_loss: float
    oracle_brier: float


@dataclass
class ArmResult:
    arm: str
    params_m: float
    step_ms: float
    train_s: float
    id_val: EvalStats
    zs_val: EvalStats
    config: dict[str, object]


def _decode_char_share_ids(code: str) -> tuple[int, int, int]:
    """Decode the 3 character share IDs directly from a 68-char GI-TCG deck share code."""
    buf = base64.b64decode(code.strip())
    if len(buf) != 51:
        raise ValueError(f"Expected 51 decoded share-code bytes, got {len(buf)}")
    last = buf[50]
    r0 = (buf[0] - last) & 0xFF
    r1 = (buf[2] - last) & 0xFF
    r2 = (buf[4] - last) & 0xFF
    r3 = (buf[6] - last) & 0xFF
    r4 = (buf[8] - last) & 0xFF
    c0 = (r0 << 4) | (r1 >> 4)
    c1 = ((r1 & 0x0F) << 8) | r2
    c2 = (r3 << 4) | (r4 >> 4)
    return (c0, c1, c2)


def _format_deck_toml(entries: list[dict[str, object]]) -> str:
    lines: list[str] = []
    for d in entries:
        name = str(d.get("name", "")).replace("\\", "\\\\").replace('"', '\\"')
        code = str(d["share_code"]).strip()
        weight = float(d.get("weight", 1.0))
        lines.append("[[deck]]")
        lines.append(f'name = "{name}"')
        lines.append(f'share_code = "{code}"')
        lines.append(f"weight = {weight:.6f}")
        lines.append("")
    return "\n".join(lines)


def _split_decks_by_heldout_chars(
    decks_path: Path,
    out_dir: Path,
    holdout_frac: float = 0.20,
    seed: int = 707,
) -> tuple[Path, Path, int, int, int]:
    """Deterministically hold out `holdout_frac` of character IDs for zero-shot evaluation."""
    data = tomllib.loads(decks_path.read_text(encoding="utf-8"))
    decks = data.get("deck", [])
    if not decks:
        raise RuntimeError(f"No [[deck]] entries found in {decks_path}")

    parsed: list[tuple[tuple[int, int, int], dict[str, object]]] = []
    all_chars: set[int] = set()
    for d in decks:
        trio = _decode_char_share_ids(str(d["share_code"]))
        all_chars.update(trio)
        parsed.append((trio, d))

    sorted_chars = sorted(all_chars)
    rng = random.Random(seed)
    n_hold = max(1, round(len(sorted_chars) * holdout_frac))
    held_out = set(rng.sample(sorted_chars, n_hold))

    train_entries: list[dict[str, object]] = []
    zs_entries: list[dict[str, object]] = []
    for trio, d in parsed:
        if any(c in held_out for c in trio):
            zs_entries.append(d)
        else:
            train_entries.append(d)

    if not train_entries or not zs_entries:
        raise RuntimeError(
            f"Degenerate char split: train={len(train_entries)}, zs={len(zs_entries)}, held_out={len(held_out)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_toml = out_dir / "tier_c_train_80pct_chars.toml"
    zs_toml = out_dir / "tier_c_zeroshot_20pct_chars.toml"
    train_toml.write_text(_format_deck_toml(train_entries), encoding="utf-8")
    zs_toml.write_text(_format_deck_toml(zs_entries), encoding="utf-8")
    return train_toml, zs_toml, len(held_out), len(train_entries), len(zs_entries)


def _alloc_collect_host(num_envs: int) -> tuple[dict[str, torch.Tensor], native.StepBufPtrs]:
    buf = {
        "obs": torch.zeros((num_envs, ACTOR_OBS_DIM), dtype=torch.float32),
        "priv": torch.zeros((num_envs, PRIVILEGED_DIM), dtype=torch.float32),
        "tok": torch.zeros((num_envs, NUM_ENTITY_TOKENS), dtype=torch.int32),
        "eq": torch.zeros((num_envs, CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "mask": torch.zeros((num_envs, ACTION_SPACE_SIZE), dtype=torch.float32),
        "next_actors": torch.zeros((num_envs,), dtype=torch.uint8),
        "rewards": torch.zeros((num_envs,), dtype=torch.float32),
        "dones": torch.zeros((num_envs,), dtype=torch.uint8),
        "winners": torch.zeros((num_envs,), dtype=torch.uint8),
        "fin_rounds": torch.zeros((num_envs,), dtype=torch.uint16),
        "fin_focus": torch.zeros((num_envs,), dtype=torch.uint8),
        "cur_rounds": torch.zeros((num_envs,), dtype=torch.uint16),
        "cur_hp_diff": torch.zeros((num_envs,), dtype=torch.int16),
        "cur_alive": torch.zeros((num_envs,), dtype=torch.uint8),
        "fin_hp_diff": torch.zeros((num_envs,), dtype=torch.int16),
        "fin_alive": torch.zeros((num_envs,), dtype=torch.uint8),
    }
    ptrs = native.StepBufPtrs(
        num_envs,
        False,
        buf["obs"].data_ptr(),
        buf["priv"].data_ptr(),
        buf["tok"].data_ptr(),
        buf["eq"].data_ptr(),
        buf["mask"].data_ptr(),
        buf["next_actors"].data_ptr(),
        buf["rewards"].data_ptr(),
        buf["dones"].data_ptr(),
        buf["winners"].data_ptr(),
        buf["fin_rounds"].data_ptr(),
        buf["fin_focus"].data_ptr(),
        buf["cur_rounds"].data_ptr(),
        buf["cur_hp_diff"].data_ptr(),
        buf["cur_alive"].data_ptr(),
        buf["fin_hp_diff"].data_ptr(),
        buf["fin_alive"].data_ptr(),
    )
    return buf, ptrs


def _load_teacher(teacher_path: str | None, device: torch.device) -> RetaimNet | None:
    if not teacher_path:
        return None
    p = Path(teacher_path)
    if not p.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {p}")
    from safetensors import safe_open

    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    cfg = RetaimNetConfig(
        d_model=int(meta.get("d_model", 384)),
        n_heads=int(meta.get("n_heads", 6)),
        n_layers=int(meta.get("n_layers", 6)),
        use_relu_sq=meta.get("use_relu_sq", "true").lower() == "true",
        ffn_mult=int(meta.get("ffn_mult", 2)),
        actor_h3_blocks=int(meta.get("actor_h3_blocks", 0)),
        critic_h3_blocks=int(meta.get("critic_h3_blocks", 1)),
        attn_backend="hybrid" if device.type == "cuda" else "sdpa",
    )
    net = RetaimNet(cfg).to(device)
    sd = load_and_verify_safetensors(str(p), cfg, device=str(device))
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.no_grad()
def _collect_dataset(
    decks_toml: Path,
    target_samples: int,
    teacher: RetaimNet | None,
    device: torch.device,
    num_envs: int,
    seed: int,
    temperature: float = 1.15,
) -> SplitDataset:
    """Collect finished-game decision transitions with teacher logits/values + exact MC outcome."""
    env = native.PyBatchEnv(
        num_envs,
        seed,
        0.0,
        str(decks_toml),
        0.0,
        0.0,
        None,
        0.0,
        1.0,
    )
    buf, ptrs = _alloc_collect_host(num_envs)
    env.encode_all_into_ptrs(ptrs)
    actors = buf["next_actors"].clone()

    # Pre-allocate output CPU buffers
    obs_out = torch.empty((target_samples, ACTOR_OBS_DIM), dtype=torch.float16)
    priv_out = torch.empty((target_samples, PRIVILEGED_DIM), dtype=torch.float16)
    tok_out = torch.empty((target_samples, NUM_ENTITY_TOKENS), dtype=torch.int32)
    eq_out = torch.empty((target_samples, CHAR_EQUIP_SLOTS), dtype=torch.int32)
    mask_out = torch.empty((target_samples, ACTION_SPACE_SIZE), dtype=torch.float16)
    lp_out = torch.empty((target_samples, ACTION_SPACE_SIZE), dtype=torch.float16)
    v_out = torch.empty((target_samples,), dtype=torch.float32)
    z_out = torch.empty((target_samples,), dtype=torch.float32)
    vj_out = torch.empty((target_samples,), dtype=torch.float32)
    hji_out = torch.empty((target_samples, 8), dtype=torch.float32)

    # Per-env active episode trajectories (only flushed when game finishes -> exact MC z)
    ep_steps: list[list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]]] = [
        [] for _ in range(num_envs)
    ]

    filled = 0
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)

    while filled < target_samples:
        cur_obs = buf["obs"].clone()
        cur_priv = buf["priv"].clone()
        cur_tok = buf["tok"].clone()
        cur_eq = buf["eq"].clone()
        cur_mask = buf["mask"].clone()
        cur_actors = actors.clone()

        if teacher is not None:
            with amp_ctx:
                lp_gpu, _, v_ora_gpu = teacher.forward_search_with_oracle(
                    cur_obs.to(device, non_blocking=True),
                    cur_tok.to(device, non_blocking=True),
                    cur_eq.to(device, non_blocking=True),
                    cur_priv.to(device, non_blocking=True),
                    cur_mask.to(device, non_blocking=True),
                )
            lp_cpu = lp_gpu.float().cpu()
            v_cpu = v_ora_gpu.float().cpu()
        else:
            # Uniform over legal actions + synthetic value for --smoke mode without checkpoint
            legal_f = (cur_mask > 0.5).float()
            cnt = legal_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            lp_cpu = torch.where(cur_mask > 0.5, torch.log(legal_f / cnt), torch.full_like(cur_mask, -1e4))
            v_cpu = torch.zeros((num_envs,), dtype=torch.float32)

        # Sample action with slight temperature for tactical state diversity
        scaled = torch.where(cur_mask > 0.5, lp_cpu / max(temperature, 1e-3), torch.full_like(lp_cpu, -1e9))
        probs = torch.softmax(scaled, dim=-1)
        actions = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)

        # Record non-trivial decision steps (>1 legal action)
        n_legal = (cur_mask > 0.5).sum(dim=1)
        for i in range(num_envs):
            if int(n_legal[i].item()) > 1:
                ep_steps[i].append(
                    (
                        int(cur_actors[i].item()),
                        cur_obs[i].to(torch.float16),
                        cur_priv[i].to(torch.float16),
                        cur_tok[i],
                        cur_eq[i],
                        cur_mask[i].to(torch.float16),
                        lp_cpu[i].to(torch.float16),
                        float(v_cpu[i].item()),
                    )
                )

        actions_i64 = actions.to(torch.int64).contiguous()
        env.step_range_into_ptrs(0, num_envs, actions_i64.data_ptr(), True, ptrs)
        dones = buf["dones"]
        winners = buf["winners"]
        actors = buf["next_actors"].clone()

        for i in range(num_envs):
            if dones[i].item() == 0:
                continue
            traj = ep_steps[i]
            ep_steps[i] = []
            if not traj:
                continue
            win_code = int(winners[i].item())  # 0=p0, 1=p1, 255=draw
            # Compute per-actor v_jump (next own-actor value delta) & hji 8-step downside barrier
            T_len = len(traj)
            for idx, (act, ob, pr, tk, eq_i, mk, lp_i, vi) in enumerate(traj):
                if filled >= target_samples:
                    break
                if win_code > 1:
                    z_val = 0.5
                elif win_code == act:
                    z_val = 1.0
                else:
                    z_val = 0.0
                # Find next value from same actor's perspective
                next_v = 2.0 * z_val - 1.0
                for j in range(idx + 1, T_len):
                    a2, _, _, _, _, _, _, v2 = traj[j]
                    next_v = v2 if a2 == act else -v2
                    break
                v_jump_val = next_v - vi

                # 8-horizon downside safety value from current actor's perspective
                hji_vec = torch.empty((8,), dtype=torch.float32)
                running_min = vi
                for h in range(8):
                    j = idx + 1 + h
                    if j < T_len:
                        a2, _, _, _, _, _, _, v2 = traj[j]
                        v_persp = v2 if a2 == act else -v2
                    else:
                        v_persp = 2.0 * z_val - 1.0
                    running_min = min(running_min, v_persp)
                    hji_vec[h] = running_min

                obs_out[filled] = ob
                priv_out[filled] = pr
                tok_out[filled] = tk
                eq_out[filled] = eq_i
                mask_out[filled] = mk
                lp_out[filled] = lp_i
                v_out[filled] = vi
                z_out[filled] = z_val
                vj_out[filled] = v_jump_val
                hji_out[filled] = hji_vec
                filled += 1
            if filled >= target_samples:
                break

    return SplitDataset(
        obs=obs_out,
        priv=priv_out,
        tok=tok_out,
        eq=eq_out,
        mask=mask_out,
        teacher_lp=lp_out,
        teacher_v=v_out,
        z_mc=z_out,
        v_jump=vj_out,
        hji_target=hji_out,
    )


def _load_bus_bin(path: str | None) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    raw = np.fromfile(str(p), dtype=np.float32)
    expected = VOCAB_SIZE * BUS_CHANNELS * 2
    if raw.size != expected:
        raise ValueError(f"Bus bin size mismatch: got {raw.size}, expected {expected}")
    prod = torch.from_numpy(raw[: VOCAB_SIZE * BUS_CHANNELS].reshape(VOCAB_SIZE, BUS_CHANNELS).copy())
    cons = torch.from_numpy(raw[VOCAB_SIZE * BUS_CHANNELS :].reshape(VOCAB_SIZE, BUS_CHANNELS).copy())
    return prod, cons


def _hl_expected_value(logits_f32: torch.Tensor) -> torch.Tensor:
    centers = torch.linspace(-1.0, 1.0, HL_NUM_BINS, device=logits_f32.device, dtype=torch.float32)
    probs = torch.softmax(logits_f32, dim=-1)
    return (probs * centers).sum(dim=-1)


def _compute_batch_loss(
    net: RetaimNetV7,
    obs: torch.Tensor,
    priv: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    mask: torch.Tensor,
    t_lp: torch.Tensor,
    t_v: torch.Tensor,
    z_mc: torch.Tensor,
    v_jump_tgt: torch.Tensor,
    hji_tgt: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = net.forward_all(obs, tok, eq, priv, mask)
    m_bool = mask > 0.5

    # 1. Policy forward-KL distillation against teacher over legal moves
    t_lp_f = torch.where(m_bool, t_lp.float(), torch.zeros_like(t_lp, dtype=torch.float32))
    s_lp_f = torch.where(m_bool, out.log_probs.float(), torch.zeros_like(out.log_probs, dtype=torch.float32))
    t_p = torch.where(m_bool, torch.exp(t_lp_f), torch.zeros_like(t_lp_f))
    pi_kl = (t_p * (t_lp_f - s_lp_f)).sum(dim=1).mean()

    # 2. Value heads (HL-Gauss expectation vs teacher V, pwin & oracle_win BCE vs exact MC z)
    v_pred = _hl_expected_value(out.v_oracle_logits.float())
    v_mse = F.mse_loss(v_pred, t_v)
    pwin_bce = F.binary_cross_entropy_with_logits(out.p_win_logit.float(), z_mc)
    ora_bce = F.binary_cross_entropy_with_logits(out.oracle_win_logit.float(), z_mc)

    # 3. Belief head (exact v6 2-part formulation: SmoothL1[:32] + BCE[32:])
    priv_f = priv.float()
    b_l1 = F.smooth_l1_loss(out.belief_pred[:, :32].float(), priv_f[:, :32], beta=1.0)
    b_bce = F.binary_cross_entropy_with_logits(out.belief_pred[:, 32:].float(), priv_f[:, 32:])
    belief_loss = b_l1 + b_bce

    loss = pi_kl + 0.5 * v_mse + 0.5 * pwin_bce + 0.5 * ora_bce + 0.25 * belief_loss

    # 4. Optional v7 structured auxiliary heads (only active on C4 / use_structured_heads)
    if out.belief_static is not None:
        bs_l1 = F.smooth_l1_loss(out.belief_static[:, :32].float(), priv_f[:, :32], beta=1.0)
        bs_bce = F.binary_cross_entropy_with_logits(out.belief_static[:, 32:].float(), priv_f[:, 32:])
        loss = loss + 0.15 * (bs_l1 + bs_bce)
    if out.hji_cbf is not None:
        loss = loss + 0.10 * expectile_loss(out.hji_cbf.float(), hji_tgt, tau=0.15)
    if out.v_jump is not None:
        loss = loss + 0.10 * F.mse_loss(out.v_jump.float(), v_jump_tgt)
    if out.mode_probs is not None:
        # Mild entropy floor bonus so ADT modes stay alive & diverse
        loss = loss - 0.005 * adt_mode_entropy(out.mode_probs).mean()

    with torch.no_grad():
        neg_inf = torch.full_like(s_lp_f, -1e9)
        t_arg = torch.where(m_bool, t_lp_f, neg_inf).argmax(dim=1)
        s_arg = torch.where(m_bool, s_lp_f, neg_inf).argmax(dim=1)
        top1 = (t_arg == s_arg).float().mean().item()
        pwin_prob = torch.sigmoid(out.p_win_logit.float())
        ora_prob = torch.sigmoid(out.oracle_win_logit.float())
        metrics = {
            "pi_kl": float(pi_kl.item()),
            "pi_top1": top1,
            "pwin_brier": float(((pwin_prob - z_mc) ** 2).mean().item()),
            "oracle_brier": float(((ora_prob - z_mc) ** 2).mean().item()),
            "v_mae": float((v_pred - t_v).abs().mean().item()),
            "belief_loss": float(belief_loss.item()),
        }
    return loss, metrics


@torch.no_grad()
def _eval_split(
    net: RetaimNetV7,
    ds: SplitDataset,
    device: torch.device,
    batch_size: int,
) -> EvalStats:
    net.eval()
    n = ds.obs.shape[0]
    totals = {"pi_kl": 0.0, "pi_top1": 0.0, "pwin_brier": 0.0, "oracle_brier": 0.0, "v_mae": 0.0, "belief_loss": 0.0}
    seen = 0
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        bs = end - start
        with amp_ctx:
            _, m = _compute_batch_loss(
                net,
                ds.obs[start:end].to(device, dtype=torch.float32, non_blocking=True),
                ds.priv[start:end].to(device, dtype=torch.float32, non_blocking=True),
                ds.tok[start:end].to(device, non_blocking=True),
                ds.eq[start:end].to(device, non_blocking=True),
                ds.mask[start:end].to(device, dtype=torch.float32, non_blocking=True),
                ds.teacher_lp[start:end].to(device, non_blocking=True),
                ds.teacher_v[start:end].to(device, non_blocking=True),
                ds.z_mc[start:end].to(device, non_blocking=True),
                ds.v_jump[start:end].to(device, non_blocking=True),
                ds.hji_target[start:end].to(device, non_blocking=True),
            )
        for k in totals:
            totals[k] += m[k] * bs
        seen += bs
    return EvalStats(**{k: v / max(1, seen) for k, v in totals.items()})


def _build_arm_configs(d_model: int, n_heads: int, n_layers: int, id_dropout: float, attn_backend: str) -> dict[str, RetaimNetV7Config]:
    common = {
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "ffn_mult": 2,
        "use_relu_sq": True,
        "id_dropout": id_dropout,
        "attn_backend": attn_backend,
    }
    return {
        "C0_v6_L4": RetaimNetV7Config.v6_baseline(**common),
        "C0_v6_iso": RetaimNetV7Config.v6_baseline(**{**common, "n_layers": n_layers + 1}),
        "C1_bus_only": RetaimNetV7Config.v6_baseline(**{**common, "use_sheaf_bus": True}),
        "C1_r0_only": RetaimNetV7Config.v6_baseline(**{**common, "use_r0_hypernet": True}),
        "C1_sdpa_only": RetaimNetV7Config.v6_baseline(**{**common, "use_sheaf_sdpa": True}),
        "C1_adt_only": RetaimNetV7Config.v6_baseline(**{**common, "use_adt_modes": True}),
        "C1_bus_sdpa": RetaimNetV7Config.v6_baseline(
            **{**common, "use_sheaf_bus": True, "use_sheaf_sdpa": True}
        ),
        "C1_sheaf_r0": RetaimNetV7Config.c1_sheaf_r0(**common),
        "C2_sheaf_sdpa": RetaimNetV7Config.c2_sheaf_sdpa(**common),
        "C2_adt": RetaimNetV7Config.c2_sheaf_sdpa(**{**common, "use_adt_modes": True}),
        "C3_evoformer": RetaimNetV7Config.c3_evoformer(**common),
        "C4_no_evo": RetaimNetV7Config.c4_full(**{**common, "use_mini_evoformer": False}),
        "C4_full": RetaimNetV7Config.c4_full(**common),
    }


def _train_and_eval_arm(
    arm_name: str,
    cfg: RetaimNetV7Config,
    train_ds: SplitDataset,
    id_val: SplitDataset,
    zs_val: SplitDataset,
    bus_tables: tuple[torch.Tensor, torch.Tensor] | None,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    compile_model: bool,
) -> ArmResult:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    net = RetaimNetV7(cfg).to(device)
    if bus_tables is not None and cfg.use_sheaf_bus:
        net.load_bus_incidence(bus_tables[0], bus_tables[1])

    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    model_exec: RetaimNetV7 = torch.compile(net, mode="default") if (compile_model and device.type == "cuda") else net  # type: ignore[assignment]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2, fused=(device.type == "cuda"))

    n_train = train_ds.obs.shape[0]
    steps_per_epoch = max(1, n_train // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.08 * total_steps))

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    t_start = time.perf_counter()
    timed_steps = 0
    timed_sec = 0.0
    global_step = 0

    for _ep in range(epochs):
        net.train()
        perm = torch.randperm(n_train, generator=gen)
        for st in range(steps_per_epoch):
            idx = perm[st * batch_size : (st + 1) * batch_size]
            global_step += 1
            if global_step <= warmup_steps:
                cur_lr = lr * (global_step / warmup_steps)
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            if global_step > 5 and device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                loss, _ = _compute_batch_loss(
                    model_exec,
                    train_ds.obs[idx].to(device, dtype=torch.float32, non_blocking=True),
                    train_ds.priv[idx].to(device, dtype=torch.float32, non_blocking=True),
                    train_ds.tok[idx].to(device, non_blocking=True),
                    train_ds.eq[idx].to(device, non_blocking=True),
                    train_ds.mask[idx].to(device, dtype=torch.float32, non_blocking=True),
                    train_ds.teacher_lp[idx].to(device, non_blocking=True),
                    train_ds.teacher_v[idx].to(device, non_blocking=True),
                    train_ds.z_mc[idx].to(device, non_blocking=True),
                    train_ds.v_jump[idx].to(device, non_blocking=True),
                    train_ds.hji_target[idx].to(device, non_blocking=True),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if global_step > 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timed_sec += time.perf_counter() - t0
                timed_steps += 1

    train_s = time.perf_counter() - t_start
    step_ms = (timed_sec / max(1, timed_steps)) * 1e3
    id_stats = _eval_split(net, id_val, device, batch_size)
    zs_stats = _eval_split(net, zs_val, device, batch_size)
    print(
        f"[{arm_name:14s}] params={params_m:5.2f}M | {step_ms:5.2f} ms/st | train={train_s:5.1f}s | "
        f"ID(KL={id_stats.pi_kl:.4f}, top1={id_stats.pi_top1*100:5.2f}%, brier={id_stats.pwin_brier:.4f}, bel={id_stats.belief_loss:.4f}) | "
        f"ZS(KL={zs_stats.pi_kl:.4f}, top1={zs_stats.pi_top1*100:5.2f}%, brier={zs_stats.pwin_brier:.4f}, bel={zs_stats.belief_loss:.4f})",
        flush=True,
    )
    return ArmResult(
        arm=arm_name,
        params_m=params_m,
        step_ms=step_ms,
        train_s=train_s,
        id_val=id_stats,
        zs_val=zs_stats,
        config=asdict(cfg),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier C RetaimNet-v7 Offline ExIt Architecture Bake-Off")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    parser.add_argument("--teacher", type=str, default=None, help="Path to teacher v6 .safetensors checkpoint")
    parser.add_argument("--bus-bin", type=str, default="../runs/gts_bus_tables_v7.bin")
    parser.add_argument("--decks", type=str, default="../decks/universal_v6.toml")
    parser.add_argument("--train-samples", type=int, default=300_000)
    parser.add_argument("--val-samples", type=int, default=40_000)
    parser.add_argument("--zs-samples", type=int, default=40_000)
    parser.add_argument("--collect-envs", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--id-dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--arms", type=str, default="C0_v6_L4,C0_v6_iso,C1_sheaf_r0,C2_sheaf_sdpa,C3_evoformer,C4_full")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    parser.add_argument("--out", type=str, default="../runs/tier_c_bakeoff_report.json")
    args = parser.parse_args()

    if args.smoke:
        args.train_samples = 512
        args.val_samples = 128
        args.zs_samples = 128
        args.collect_envs = 32
        args.d_model = 64
        args.heads = 4
        args.layers = 2
        args.epochs = 1
        args.batch_size = 64
        args.teacher = None
        args.compile = False
        if not Path(args.decks).exists():
            args.decks = "../decks/meta.toml"

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    attn_backend = "efficient" if device.type == "cuda" else "sdpa"
    print(f"[Tier C Bake-Off] device={device} | d={args.d_model} h={args.heads} L={args.layers} | id_drop={args.id_dropout}", flush=True)

    cache_dir = Path("../runs/tier_c_cache")
    train_toml, zs_toml, n_held, n_tr_decks, n_zs_decks = _split_decks_by_heldout_chars(
        Path(args.decks), cache_dir, holdout_frac=0.20, seed=args.seed
    )
    print(
        f"[Tier C Split] held_out_chars={n_held} (20%) | train_decks={n_tr_decks} | zero_shot_decks={n_zs_decks}",
        flush=True,
    )

    bus_tables = _load_bus_bin(args.bus_bin)
    print(f"[Tier C Bus] loaded={bus_tables is not None} ({args.bus_bin})", flush=True)

    teacher = _load_teacher(args.teacher, device)
    t_col = time.perf_counter()
    train_ds = _collect_dataset(train_toml, args.train_samples, teacher, device, args.collect_envs, seed=args.seed + 1)
    id_val = _collect_dataset(train_toml, args.val_samples, teacher, device, args.collect_envs, seed=args.seed + 2)
    zs_val = _collect_dataset(zs_toml, args.zs_samples, teacher, device, args.collect_envs, seed=args.seed + 3)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[Tier C Data] collected train={args.train_samples}, id_val={args.val_samples}, zs_val={args.zs_samples} "
        f"in {time.perf_counter() - t_col:.1f}s",
        flush=True,
    )

    arm_cfgs = _build_arm_configs(args.d_model, args.heads, args.layers, args.id_dropout, attn_backend)
    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    results: list[ArmResult] = []
    for arm_name in selected:
        if arm_name not in arm_cfgs:
            raise ValueError(f"Unknown arm {arm_name!r}, valid: {list(arm_cfgs.keys())}")
        res = _train_and_eval_arm(
            arm_name=arm_name,
            cfg=arm_cfgs[arm_name],
            train_ds=train_ds,
            id_val=id_val,
            zs_val=zs_val,
            bus_tables=bus_tables,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            compile_model=args.compile,
        )
        results.append(res)

    # Summary comparison table vs C0_v6_iso (or first arm)
    ref = next((r for r in results if r.arm == "C0_v6_iso"), results[0])
    print("\n=== TIER C ARCHITECTURE BAKE-OFF SUMMARY (Delta vs " + ref.arm + ") ===", flush=True)
    print(
        f"{'Arm':14s} | {'Params':>6s} | {'ms/st':>6s} | {'ID KL':>7s} {'(dKL)':>8s} | {'ID Top1':>7s} | "
        f"{'ZS KL':>7s} {'(dKL)':>8s} | {'ZS Top1':>7s} | {'ZS Brier':>8s}",
        flush=True,
    )
    for r in results:
        d_id = r.id_val.pi_kl - ref.id_val.pi_kl
        d_zs = r.zs_val.pi_kl - ref.zs_val.pi_kl
        print(
            f"{r.arm:14s} | {r.params_m:5.2f}M | {r.step_ms:6.2f} | "
            f"{r.id_val.pi_kl:7.4f} ({d_id:+7.4f}) | {r.id_val.pi_top1*100:6.2f}% | "
            f"{r.zs_val.pi_kl:7.4f} ({d_zs:+7.4f}) | {r.zs_val.pi_top1*100:6.2f}% | {r.zs_val.pwin_brier:8.4f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "held_out_chars": n_held,
        "train_decks": n_tr_decks,
        "zs_decks": n_zs_decks,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "zs_samples": args.zs_samples,
        "results": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Tier C] Wrote report -> {os.path.abspath(out_path)}", flush=True)


if __name__ == "__main__":
    main()
