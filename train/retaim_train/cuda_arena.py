# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-new-FFI batched paired-mirror Arena (`v6` & `v7`) reusing `PyBatchEnv`.

Evaluates candidate `net_a` vs frozen `net_b` across 3 fixed-deal pools (`meta`,
`live_meta`, `community`) with paired-mirror 95% CIs, Brier, 10-bin ECE, and
on-policy 1-ply `E_{a~pi}[Q_1ply] - V_pub` Markout diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import _retaim_native as native
from .eval import _alloc_eval_host, _net_schema_version
from .model import (
    ACTION_SPACE_SIZE,
    RetaimNet,
    RetaimNetConfig,
    load_and_verify_safetensors,
)
from .model_v7 import (
    ARCH_V7_NAME,
    RetaimNetV7,
    RetaimNetV7Config,
    load_and_verify_safetensors_v7,
)
from .model_v9 import (
    _TRAIN_ONLY_EXPORT_PREFIXES,
    ARCH_V9_NAME,
    RetaimNetV9,
    RetaimNetV9Config,
)
from .model_v12 import (
    ARCH_V12_NAME,
    RetaimNetV12,
    RetaimNetV12Config,
    load_and_verify_safetensors_v12,
)

EvalNet = RetaimNet | RetaimNetV7 | RetaimNetV9 | RetaimNetV12
ECE_BINS = 10
Z_95 = 1.959963984540054


@dataclass
class ArenaPoolResult:
    pool: str
    num_pairs: int
    total_games: int
    a_wins: int
    a_losses: int
    draws: int
    a_score: float
    paired_score_ci_95: tuple[float, float]
    elo_delta: float
    paired_elo_ci_95: tuple[float, float]
    a_2_0: int
    split_1_1: int
    a_0_2: int
    brier_a: float | None
    ece_a: float | None
    brier_b: float | None
    ece_b: float | None
    on_policy_q_minus_v: float | None


def elo_delta_from_score(p: float) -> float:
    pc = min(max(p, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(pc / (1.0 - pc))


def wilson_ci_95(wins: float, total: int) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    n = float(total)
    p = wins / n
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z_95 / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def paired_score_ci_95(pair_means: list[float]) -> tuple[float, float]:
    m = len(pair_means)
    if m < 2:
        return (0.0, 1.0)
    mean = sum(pair_means) / m
    var = sum((d - mean) ** 2 for d in pair_means) / (m - 1)
    if var == 0.0:
        return wilson_ci_95(2.0 * sum(pair_means), 2 * m)
    se = math.sqrt(var / m)
    half = Z_95 * se
    return (max(0.0, mean - half), min(1.0, mean + half))


def compute_brier_ece(preds: list[float], labels: list[float]) -> tuple[float | None, float | None]:
    n = len(preds)
    if n == 0:
        return (None, None)
    brier = sum((p - y) ** 2 for p, y in zip(preds, labels)) / n
    bin_cnt = [0] * ECE_BINS
    bin_p = [0.0] * ECE_BINS
    bin_y = [0.0] * ECE_BINS
    for p, y in zip(preds, labels):
        pc = min(max(p, 0.0), 1.0)
        yc = min(max(y, 0.0), 1.0)
        b = min(int(pc * ECE_BINS), ECE_BINS - 1)
        bin_cnt[b] += 1
        bin_p[b] += pc
        bin_y[b] += yc
    ece = 0.0
    for b in range(ECE_BINS):
        if bin_cnt[b] > 0:
            ece += (bin_cnt[b] / n) * abs(bin_p[b] / bin_cnt[b] - bin_y[b] / bin_cnt[b])
    return (brier, ece)


def _meta_bool(meta: dict[str, str], key: str, default: bool) -> bool:
    if key not in meta:
        return default
    return meta[key].strip().lower() == "true"


def load_eval_net(
    path: str | Path,
    device: torch.device,
    attn_backend: str | None = None,
) -> tuple[EvalNet, str]:
    """Auto-dispatch `RetaimNet` (`v6`) or `RetaimNetV7` (`v7`) from safetensors metadata."""
    from safetensors import safe_open

    p = str(path)
    with safe_open(p, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    arch = meta.get("arch", "")
    use_relu_sq = _meta_bool(meta, "use_relu_sq", _meta_bool(meta, "relu_sq", True))
    if arch == ARCH_V12_NAME:
        import os

        defaults12 = RetaimNetV12Config()
        meta_sem_src = meta.get("sem_table_source", "embedded_v10")
        meta_bus_src = meta.get("bus_table_source", "embedded_v10")
        env_sem_path = os.environ.get("RETAIM_V12_STATIC_SEM_BIN")
        env_bus_path = os.environ.get("RETAIM_V12_GTS_BUS_BIN")
        if meta_sem_src != "embedded_v10" and not env_sem_path:
            raise ValueError(
                f"v12 checkpoint {p} requires static_sem sidecar ({meta_sem_src!r}); "
                "set RETAIM_V12_STATIC_SEM_BIN to the matching file"
            )
        if meta_bus_src != "embedded_v10" and not env_bus_path:
            raise ValueError(
                f"v12 checkpoint {p} requires gts_bus sidecar ({meta_bus_src!r}); "
                "set RETAIM_V12_GTS_BUS_BIN to the matching file"
            )
        cfg12 = RetaimNetV12Config(
            d_model=int(meta["d_model"]),
            n_heads=int(meta.get("n_heads", meta.get("heads", defaults12.n_heads))),
            n_layers=int(meta.get("n_layers", meta.get("layers", defaults12.n_layers))),
            use_relu_sq=use_relu_sq,
            ffn_mult=int(meta.get("ffn_mult", defaults12.ffn_mult)),
            actor_h3_blocks=int(meta.get("actor_h3_blocks", defaults12.actor_h3_blocks)),
            critic_h3_blocks=int(meta.get("critic_h3_blocks", defaults12.critic_h3_blocks)),
            attn_backend=attn_backend or defaults12.attn_backend,
            use_full_bus128=_meta_bool(meta, "use_full_bus128", defaults12.use_full_bus128),
            bus_channels=int(meta.get("bus_channels", defaults12.bus_channels)),
            id_soft_cap_radius=float(meta.get("id_soft_cap_radius", defaults12.id_soft_cap_radius)),
            privileged_dim=int(meta.get("privileged_dim", defaults12.privileged_dim)),
            use_peri_ln=_meta_bool(meta, "use_peri_ln", defaults12.use_peri_ln),
            use_factored_mulligan=_meta_bool(meta, "factored_mulligan", defaults12.use_factored_mulligan),
            static_sem_v12_path=env_sem_path if meta_sem_src != "embedded_v10" else None,
            gts_bus_v12_path=env_bus_path if meta_bus_src != "embedded_v10" else None,
        )
        sd12, _meta12 = load_and_verify_safetensors_v12(p, cfg12, device=device)
        net12 = RetaimNetV12(cfg12).to(device)
        net12.load_state_dict(sd12, strict=True)
        net12.eval()
        return net12, arch
    if arch == ARCH_V9_NAME:
        defaults9 = RetaimNetV9Config()
        sv9 = int(meta.get("schema_version", "9"))
        dims_parts = str(meta.get("dims", "")).split(",")
        pdim9 = (
            int(dims_parts[4])
            if len(dims_parts) >= 5 and dims_parts[4].isdigit()
            else (int(native.V10_PRIVILEGED_DIM) if sv9 == 10 else defaults9.privileged_dim)
        )
        use_v10_bus9 = (sv9 == 10) or (
            meta.get("gts_bus_prefix_hash") == str(native.GTS_BUS_V10_PREFIX_HASH_HEX)
        )
        cfg9 = RetaimNetV9Config(
            d_model=int(meta["d_model"]),
            n_heads=int(meta.get("n_heads", meta.get("heads", defaults9.n_heads))),
            n_layers=int(meta.get("n_layers", meta.get("layers", defaults9.n_layers))),
            use_relu_sq=use_relu_sq,
            ffn_mult=int(meta.get("ffn_mult", defaults9.ffn_mult)),
            actor_h3_blocks=int(meta.get("actor_h3_blocks", defaults9.actor_h3_blocks)),
            critic_h3_blocks=int(meta.get("critic_h3_blocks", defaults9.critic_h3_blocks)),
            attn_backend=attn_backend or defaults9.attn_backend,
            use_gts_ir_net=_meta_bool(meta, "use_gts_ir_net", defaults9.use_gts_ir_net),
            use_block_attnres=_meta_bool(meta, "use_block_attnres", defaults9.use_block_attnres),
            attnres_groups=int(meta.get("attnres_groups", defaults9.attnres_groups)),
            use_full_bus96=_meta_bool(meta, "use_full_bus96", defaults9.use_full_bus96),
            use_r0_deck_compiler=_meta_bool(meta, "use_r0_deck_compiler", defaults9.use_r0_deck_compiler),
            use_adt_modes=_meta_bool(meta, "use_adt_modes", defaults9.use_adt_modes),
            use_sheaf_equip=_meta_bool(meta, "use_sheaf_equip", defaults9.use_sheaf_equip),
            use_simple_deck_pool=_meta_bool(meta, "use_simple_deck_pool", defaults9.use_simple_deck_pool),
            use_isotropic_96=_meta_bool(meta, "use_isotropic_96", defaults9.use_isotropic_96),
            use_peri_ln=_meta_bool(meta, "use_peri_ln", defaults9.use_peri_ln),
            bus_channels=int(meta.get("bus_channels", defaults9.bus_channels)),
            r0_d_model=int(meta.get("r0_d_model", defaults9.r0_d_model)),
            r0_n_heads=int(meta.get("r0_n_heads", defaults9.r0_n_heads)),
            r0_n_layers=int(meta.get("r0_n_layers", defaults9.r0_n_layers)),
            adt_num_modes=int(meta.get("adt_num_modes", defaults9.adt_num_modes)),
            id_soft_cap_radius=float(meta.get("id_soft_cap_radius", defaults9.id_soft_cap_radius)),
            use_critic_opp_hand=False,
            schema_version=sv9,
            privileged_dim=pdim9,
            use_v10_bus_tables=use_v10_bus9,
        )
        net9 = RetaimNetV9(cfg9).to(device)
        from .model_v9 import load_and_verify_safetensors_v9

        sd9, meta9 = load_and_verify_safetensors_v9(p, cfg9, device=device, strict_meta=True)
        incompat = net9.load_state_dict(sd9, strict=False)
        bad_missing = [
            k for k in incompat.missing_keys if not any(k.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES)
        ]
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"v9 eval load mismatch for {p}: missing={bad_missing}, unexpected={incompat.unexpected_keys}"
            )
        net9._id_emb_baked = meta9.get("id_emb_baked") == "true"
        net9.eval()
        return net9, arch
    if arch == ARCH_V7_NAME or "v7" in arch:
        defaults = RetaimNetV7Config()
        cfg = RetaimNetV7Config(
            d_model=int(meta["d_model"]),
            n_heads=int(meta.get("n_heads", meta.get("heads", defaults.n_heads))),
            n_layers=int(meta.get("n_layers", meta.get("layers", defaults.n_layers))),
            use_relu_sq=use_relu_sq,
            ffn_mult=int(meta.get("ffn_mult", defaults.ffn_mult)),
            actor_h3_blocks=int(meta.get("actor_h3_blocks", defaults.actor_h3_blocks)),
            critic_h3_blocks=int(meta.get("critic_h3_blocks", defaults.critic_h3_blocks)),
            attn_backend=attn_backend or defaults.attn_backend,
            use_sheaf_bus=_meta_bool(meta, "use_sheaf_bus", defaults.use_sheaf_bus),
            use_r0_hypernet=_meta_bool(meta, "use_r0_hypernet", defaults.use_r0_hypernet),
            use_sheaf_sdpa=_meta_bool(meta, "use_sheaf_sdpa", defaults.use_sheaf_sdpa),
            use_mini_evoformer=_meta_bool(meta, "use_mini_evoformer", defaults.use_mini_evoformer),
            use_adt_modes=_meta_bool(meta, "use_adt_modes", defaults.use_adt_modes),
            use_structured_heads=_meta_bool(meta, "use_structured_heads", defaults.use_structured_heads),
            bus_channels=int(meta.get("bus_channels", defaults.bus_channels)),
            r0_d_model=int(meta.get("r0_d_model", defaults.r0_d_model)),
            r0_n_heads=int(meta.get("r0_n_heads", defaults.r0_n_heads)),
            r0_n_layers=int(meta.get("r0_n_layers", defaults.r0_n_layers)),
            pair_dim=int(meta.get("pair_dim", defaults.pair_dim)),
            adt_num_modes=int(meta.get("adt_num_modes", defaults.adt_num_modes)),
        )
        sd = load_and_verify_safetensors_v7(p, cfg, device=device)
        net = RetaimNetV7(cfg).to(device)
        net.load_state_dict(sd, strict=True)
        net.eval()
        return net, arch
    defaults6 = RetaimNetConfig()
    cfg6 = RetaimNetConfig(
        d_model=int(meta["d_model"]),
        n_heads=int(meta.get("n_heads", meta.get("heads", defaults6.n_heads))),
        n_layers=int(meta.get("n_layers", meta.get("layers", defaults6.n_layers))),
        use_relu_sq=use_relu_sq,
        ffn_mult=int(meta.get("ffn_mult", defaults6.ffn_mult)),
        actor_h3_blocks=int(meta.get("actor_h3_blocks", defaults6.actor_h3_blocks)),
        critic_h3_blocks=int(meta.get("critic_h3_blocks", defaults6.critic_h3_blocks)),
        attn_backend=attn_backend or defaults6.attn_backend,
    )
    sd = load_and_verify_safetensors(p, cfg6, device=device, allow_legacy_arch=True)
    net6 = RetaimNet(cfg6).to(device)
    net6.load_state_dict(sd, strict=True)
    net6.eval()
    return net6, arch or "v6"


@torch.no_grad()
def _compute_on_policy_1ply_markout_weighted(
    net: EvalNet,
    device: torch.device,
    buf: dict[str, torch.Tensor],
    env: native.PyBatchEnv,
    finished: list[bool],
    num_roots: int,
    top_k: int = 4,
    amp_dtype: torch.dtype | None = None,
    all_active_roots: bool = False,
    unbiased_tail: bool = True,
    tail_seed: int = 0,
) -> tuple[float, int]:
    """Return `(sum_gap, count)` for on-policy `E_{a~pi}[Q_1ply(s, a) - V_pub(s)]`."""
    n = min(num_roots, len(finished))
    if n <= 0:
        return (0.0, 0)
    if all_active_roots:
        valid_root_cpu = torch.tensor([not finished[i] for i in range(n)], dtype=torch.bool)
    else:
        next_actors = buf["next_actors"][:n].tolist()
        valid_root_cpu = torch.tensor(
            [(not finished[i]) and (next_actors[i] == (i % 2)) for i in range(n)],
            dtype=torch.bool,
        )
    if not bool(valid_root_cpu.any().item()):
        return (0.0, 0)

    obs_t = buf["obs"][:n].to(device)
    tok_t = buf["tok"][:n].to(device)
    eq_t = buf["eq"][:n].to(device)
    msk_t = buf["mask"][:n].to(device)
    md_t = buf["my_deck"][:n].to(device) if isinstance(net, RetaimNetV9) else None
    mb_t = (
        buf["my_pile_bag"][:n].to(device)
        if (isinstance(net, RetaimNetV12) and "my_pile_bag" in buf)
        else None
    )
    ob_t = (
        buf["opp_played_bag"][:n].to(device)
        if (isinstance(net, RetaimNetV12) and "opp_played_bag" in buf)
        else None
    )
    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            if isinstance(net, RetaimNetV12):
                lp_t, v_pub_t = net.forward_search(
                    obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                )
            elif md_t is not None:
                lp_t, v_pub_t = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
            else:
                lp_t, v_pub_t = net.forward_search(obs_t, tok_t, eq_t, msk_t)
    else:
        if isinstance(net, RetaimNetV12):
            lp_t, v_pub_t = net.forward_search(
                obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
            )
        elif md_t is not None:
            lp_t, v_pub_t = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
        else:
            lp_t, v_pub_t = net.forward_search(obs_t, tok_t, eq_t, msk_t)

    # Mask illegal actions before softmax / top-k so padded/invalid slots never get mass.
    legal_bool = msk_t > 0.5
    lp_masked = torch.where(legal_bool, lp_t.float(), torch.full_like(lp_t.float(), -1e9))
    probs = torch.where(legal_bool, torch.softmax(lp_masked, dim=-1), torch.zeros_like(lp_masked))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    k = max(1, min(int(top_k), ACTION_SPACE_SIZE))
    if unbiased_tail:
        k_det = max(0, k - 1)
        if k_det > 0:
            det_p, det_a = torch.topk(probs, k=k_det, dim=-1)
            tail_probs = probs.clone().scatter_(-1, det_a, 0.0)
        else:
            det_p = probs[:, :0]
            det_a = torch.empty((n, 0), dtype=torch.long, device=device)
            tail_probs = probs.clone()
        tail_probs = torch.where(legal_bool, tail_probs, torch.zeros_like(tail_probs))
        tail_mass = tail_probs.sum(dim=-1)
        has_tail = tail_mass > 1e-8
        # Fallback to a valid legal index (weight 0.0) for rows with no tail mass (B4).
        fallback_a = legal_bool.float().argmax(dim=-1, keepdim=True)
        tail_a = fallback_a.clone()
        if bool(has_tail.any().item()):
            t_gen = torch.Generator(device="cpu").manual_seed((int(tail_seed) + 0x7A11) & 0x7FFFFFFF)
            t_probs_cpu = tail_probs[has_tail].detach().to(device="cpu", dtype=torch.float32)
            t_probs_cpu = t_probs_cpu / t_probs_cpu.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled_cpu = torch.multinomial(t_probs_cpu, num_samples=1, generator=t_gen)
            tail_a[has_tail] = sampled_cpu.to(device=device, dtype=torch.long)
        cand_a = torch.cat([det_a, tail_a], dim=-1)
        tail_w = torch.where(has_tail, tail_mass, torch.zeros_like(tail_mass)).unsqueeze(-1)
        top_p = torch.cat([det_p, tail_w], dim=-1)
        top_a_cpu = cand_a.to(torch.int64).cpu().contiguous()
    else:
        top_p, top_a = torch.topk(probs, k=k, dim=-1)
        top_a_cpu = top_a.to(torch.int64).cpu().contiguous()

    nk = n * k
    env_sv = int(getattr(env, "schema_version", 9))
    env_pdim = int(getattr(env, "priv_dim", native.PRIVILEGED_DIM))
    if env_sv == 12:
        c_buf, c_ptrs = _alloc_eval_host(nk, priv_dim=env_pdim, schema_version=12)
    else:
        c_buf, c_ptrs = _alloc_eval_host(nk, priv_dim=env_pdim)
    env.expand_topk_into_ptrs(n, k, top_a_cpu.data_ptr(), c_ptrs, 0)

    c_obs_d = c_buf["obs"].to(device)
    c_tok_d = c_buf["tok"].to(device)
    c_eq_d = c_buf["eq"].to(device)
    c_msk_d = c_buf["mask"].to(device)
    c_md_d = c_buf["my_deck"][:nk].to(device) if md_t is not None else None
    c_mb_d = (
        c_buf["my_pile_bag"][:nk].to(device)
        if (isinstance(net, RetaimNetV12) and "my_pile_bag" in c_buf)
        else None
    )
    c_ob_d = (
        c_buf["opp_played_bag"][:nk].to(device)
        if (isinstance(net, RetaimNetV12) and "opp_played_bag" in c_buf)
        else None
    )
    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            if isinstance(net, RetaimNetV12):
                _, c_v = net.forward_search(
                    c_obs_d, c_tok_d, c_eq_d, c_msk_d, my_pile_bag_ids=c_mb_d, opp_played_bag_ids=c_ob_d
                )
            elif c_md_d is not None:
                _, c_v = net.forward_search(c_obs_d, c_tok_d, c_eq_d, c_msk_d, my_deck_ids=c_md_d)
            else:
                _, c_v = net.forward_search(c_obs_d, c_tok_d, c_eq_d, c_msk_d)
    else:
        if isinstance(net, RetaimNetV12):
            _, c_v = net.forward_search(
                c_obs_d, c_tok_d, c_eq_d, c_msk_d, my_pile_bag_ids=c_mb_d, opp_played_bag_ids=c_ob_d
            )
        elif c_md_d is not None:
            _, c_v = net.forward_search(c_obs_d, c_tok_d, c_eq_d, c_msk_d, my_deck_ids=c_md_d)
        else:
            _, c_v = net.forward_search(c_obs_d, c_tok_d, c_eq_d, c_msk_d)

    c_v = c_v.float().view(n, k)
    v_pub = v_pub_t.float()
    c_dones = c_buf["dones"].view(n, k).to(device)
    # `done == 2` denotes padded / illegal slot (`vec_env.rs:1580`); `done == 1` is terminal.
    valid_child = c_dones != 2
    c_term = c_dones == 1
    c_win = c_buf["winners"].view(n, k).to(device)
    c_act = c_buf["next_actors"].view(n, k).to(device)
    parent_act = buf["next_actors"][:n].to(device).view(n, 1)

    q_child = torch.where(c_act == parent_act, c_v, -c_v)
    q_term = torch.where(c_win == parent_act, 1.0, torch.where(c_win <= 1, -1.0, 0.0))
    q_eff = torch.where(c_term, q_term, q_child)

    w = torch.where(valid_child, top_p, torch.zeros_like(top_p))
    w_sum = w.sum(dim=-1, keepdim=True)
    has_child = w_sum.squeeze(-1) > 1e-8
    w_norm = w / w_sum.clamp_min(1e-8)
    e_q = (w_norm * q_eff).sum(dim=-1)

    keep_roots = valid_root_cpu.to(device) & has_child
    cnt = int(keep_roots.sum().item())
    if cnt == 0:
        return (0.0, 0)
    return (float((e_q[keep_roots] - v_pub[keep_roots]).sum().item()), cnt)


@torch.no_grad()
def _compute_on_policy_1ply_markout(
    net: EvalNet,
    device: torch.device,
    buf: dict[str, torch.Tensor],
    env: native.PyBatchEnv,
    finished: list[bool],
    num_roots: int,
    top_k: int = 4,
    amp_dtype: torch.dtype | None = None,
    all_active_roots: bool = False,
    unbiased_tail: bool = True,
    tail_seed: int = 0,
) -> float | None:
    """Compute on-policy `E_{a~pi}[Q_1ply(s, a) - V_pub(s)]` over active roots."""
    s_sum, s_cnt = _compute_on_policy_1ply_markout_weighted(
        net,
        device,
        buf,
        env,
        finished,
        num_roots=num_roots,
        top_k=top_k,
        amp_dtype=amp_dtype,
        all_active_roots=all_active_roots,
        unbiased_tail=unbiased_tail,
        tail_seed=tail_seed,
    )
    return (s_sum / s_cnt) if s_cnt > 0 else None


@torch.no_grad()
def measure_on_policy_1ply_markout(
    net: EvalNet,
    device: torch.device,
    decks_path: str | None,
    num_roots: int = 64,
    seed: int = 42,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    warmup_steps: int | tuple[int, ...] = 8,
    top_k: int = 4,
    *,
    stochastic_warmup: bool = False,
    v9_curriculum: bool = False,
    sharp_decks_path: str | None = None,
    v9_slice_probs: list[float] | tuple[float, ...] | None = None,
    v9_sharp_mirror_prob: float = 0.0,
    independent_envs: bool = False,
    unbiased_tail: bool = True,
    tail_seed: int | None = None,
) -> float | None:
    """Self-contained helper for Gate 6: step `num_roots` envs and measure `E_pi[Q_1ply - V_pub]`."""
    raw_steps = (warmup_steps,) if isinstance(warmup_steps, int) else warmup_steps
    checkpoints = sorted({int(s) for s in raw_steps if int(s) >= 0})
    if not checkpoints:
        return None
    checkpoints_set = set(checkpoints)
    max_step = checkpoints[-1]

    n = max(2, num_roots + (num_roots % 2))
    sv = _net_schema_version(net)
    use_independent = v9_curriculum or independent_envs
    if use_independent:
        env = native.PyBatchEnv(n, seed, 0.0, decks_path, 0.0, 0.0, None, 0.0, 1.0, sv)
        if v9_curriculum:
            probs_arg = [float(x) for x in v9_slice_probs] if v9_slice_probs is not None else None
            env.configure_v9_curriculum(sharp_decks_path, probs_arg, float(v9_sharp_mirror_prob))
        all_active_roots = True
    else:
        env = native.PyBatchEnv.paired_eval(n, seed, decks_path, schema_version=sv)
        all_active_roots = False

    buf, ptrs = _alloc_eval_host(n, priv_dim=env.priv_dim, schema_version=sv)
    env.encode_all_into_ptrs(ptrs)
    finished = [False] * n
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 0x51A7) if stochastic_warmup else None
    total_sum = 0.0
    total_cnt = 0

    for step in range(max_step + 1):
        if step in checkpoints_set:
            s_sum, s_cnt = _compute_on_policy_1ply_markout_weighted(
                net,
                device,
                buf,
                env,
                finished,
                num_roots=n,
                top_k=top_k,
                amp_dtype=amp_dtype,
                all_active_roots=all_active_roots,
                unbiased_tail=unbiased_tail,
                tail_seed=(seed if tail_seed is None else tail_seed) + step * 31,
            )
            total_sum += s_sum
            total_cnt += s_cnt
        if step == max_step or all(finished):
            break
        obs_t = buf["obs"].to(device)
        tok_t = buf["tok"].to(device)
        eq_t = buf["eq"].to(device)
        msk_t = buf["mask"].to(device)
        md_t = buf["my_deck"].to(device) if isinstance(net, RetaimNetV9) else None
        mb_t = (
            buf["my_pile_bag"].to(device)
            if (isinstance(net, RetaimNetV12) and "my_pile_bag" in buf)
            else None
        )
        ob_t = (
            buf["opp_played_bag"].to(device)
            if (isinstance(net, RetaimNetV12) and "opp_played_bag" in buf)
            else None
        )
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                if isinstance(net, RetaimNetV12):
                    lp_t, _ = net.forward_search(
                        obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                    )
                elif md_t is not None:
                    lp_t, _ = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                else:
                    lp_t, _ = net.forward_search(obs_t, tok_t, eq_t, msk_t)
        else:
            if isinstance(net, RetaimNetV12):
                lp_t, _ = net.forward_search(
                    obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                )
            elif md_t is not None:
                lp_t, _ = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
            else:
                lp_t, _ = net.forward_search(obs_t, tok_t, eq_t, msk_t)
        if stochastic_warmup and gen is not None:
            lp_masked = torch.where(msk_t > 0.5, lp_t.float(), torch.full_like(lp_t.float(), -1e9))
            probs = torch.softmax(lp_masked, dim=-1).cpu()
            probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
            row_sums = probs.sum(dim=-1)
            argmax_acts = lp_masked.argmax(dim=-1).to(torch.int64).cpu()
            safe_probs = probs.clone()
            bad_rows = row_sums <= 0.0
            if bool(bad_rows.any().item()):
                safe_probs[bad_rows] = 0.0
                safe_probs[bad_rows, argmax_acts[bad_rows]] = 1.0
            acts = torch.multinomial(safe_probs, 1, generator=gen).squeeze(-1).to(torch.int64).contiguous()
            if bool(bad_rows.any().item()):
                acts[bad_rows] = argmax_acts[bad_rows]
        else:
            acts = lp_t.argmax(dim=-1).to(torch.int64).cpu().contiguous()
        for i in range(n):
            if finished[i]:
                acts[i] = 67
        env.step_range_into_ptrs(0, n, acts.data_ptr(), True, ptrs)
        dones = buf["dones"].tolist()
        for i in range(n):
            if dones[i]:
                finished[i] = True
    return (total_sum / total_cnt) if total_cnt > 0 else None


@torch.no_grad()
def run_cuda_arena_pool(
    net_a: EvalNet,
    net_b: EvalNet,
    device: torch.device,
    decks_path: str,
    pool_label: str,
    num_games: int = 256,
    seed: int = 42,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    max_steps: int = 512,
    markout_sample: int = 0,
    fast_op_patches: list[tuple[int, int]] | None = None,
    roll_dice_count: int = 8,
) -> ArenaPoolResult:
    """Run paired-mirror 0-sim evaluation of `net_a` vs `net_b` on one TOML deck pool."""
    if not (1 <= roll_dice_count <= 16):
        raise ValueError(f"invalid roll_dice_count={roll_dice_count} (expected 1..16)")
    num_pairs = max(1, (num_games + 1) // 2)
    total_games = num_pairs * 2
    sv_a = _net_schema_version(net_a)
    sv_b = _net_schema_version(net_b)
    pdim_a = (
        int(native.V12_PRIVILEGED_DIM)
        if sv_a == 12
        else (int(native.V10_PRIVILEGED_DIM) if sv_a == 10 else int(native.PRIVILEGED_DIM))
    )
    pdim_b = (
        int(native.V12_PRIVILEGED_DIM)
        if sv_b == 12
        else (int(native.V10_PRIVILEGED_DIM) if sv_b == 10 else int(native.PRIVILEGED_DIM))
    )
    env = native.PyBatchEnv.paired_eval(total_games, seed, decks_path, schema_version=sv_a)
    if roll_dice_count != 8:
        env.set_roll_dice_count(roll_dice_count)
    if fast_op_patches:
        env.patch_fast_op_nums(fast_op_patches)
    buf, ptrs = _alloc_eval_host(total_games, priv_dim=pdim_a, schema_version=sv_a)
    buf_b, ptrs_b = (
        _alloc_eval_host(total_games, priv_dim=pdim_b, schema_version=sv_b) if sv_a != sv_b else (buf, ptrs)
    )
    env.encode_all_into_ptrs(ptrs)

    finished = [False] * total_games
    outcomes = [0.5] * total_games
    preds_a_game: list[list[float]] = [[] for _ in range(total_games)]
    preds_b_game: list[list[float]] = [[] for _ in range(total_games)]
    chosen = torch.full((total_games,), 67, dtype=torch.int64)
    markout_val: float | None = None

    for step in range(max_steps):
        if all(finished):
            break
        next_actors = buf["next_actors"].tolist()
        idx_a = [i for i in range(total_games) if (not finished[i]) and next_actors[i] == (i % 2)]
        idx_b = [i for i in range(total_games) if (not finished[i]) and next_actors[i] != (i % 2)]

        if markout_val is None and markout_sample > 0 and step >= 8 and idx_a:
            markout_val = _compute_on_policy_1ply_markout(
                net_a,
                device,
                buf,
                env,
                finished,
                num_roots=min(markout_sample, total_games),
                amp_dtype=amp_dtype,
            )

        pred_map: dict[int, int] = {}
        if idx_b and sv_a != sv_b:
            env.set_schema_version(sv_b)
            try:
                env.encode_all_into_ptrs(ptrs_b)
            finally:
                env.set_schema_version(sv_a)
        for idxs, net, store, side_buf in (
            (idx_a, net_a, preds_a_game, buf),
            (idx_b, net_b, preds_b_game, buf_b),
        ):
            if not idxs:
                continue
            idx_t = torch.tensor(idxs, dtype=torch.long)
            obs_t = side_buf["obs"].index_select(0, idx_t).to(device)
            tok_t = side_buf["tok"].index_select(0, idx_t).to(device)
            eq_t = side_buf["eq"].index_select(0, idx_t).to(device)
            msk_t = side_buf["mask"].index_select(0, idx_t).to(device)
            md_t = (
                side_buf["my_deck"].index_select(0, idx_t).to(device)
                if isinstance(net, RetaimNetV9)
                else None
            )
            mb_t = (
                side_buf["my_pile_bag"].index_select(0, idx_t).to(device)
                if (isinstance(net, RetaimNetV12) and "my_pile_bag" in side_buf)
                else None
            )
            ob_t = (
                side_buf["opp_played_bag"].index_select(0, idx_t).to(device)
                if (isinstance(net, RetaimNetV12) and "opp_played_bag" in side_buf)
                else None
            )
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    if isinstance(net, RetaimNetV12):
                        lp_t, val_t = net.forward_search(
                            obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                        )
                    elif md_t is not None:
                        lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                    else:
                        lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t)
            else:
                if isinstance(net, RetaimNetV12):
                    lp_t, val_t = net.forward_search(
                        obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                    )
                elif md_t is not None:
                    lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                else:
                    lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t)
            acts = lp_t.argmax(dim=-1).cpu().tolist()
            pwins = ((val_t.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu().tolist()
            for gi, act, pw in zip(idxs, acts, pwins):
                pred_map[gi] = int(act)
                store[gi].append(float(pw))

        for i in range(total_games):
            chosen[i] = 67 if finished[i] else pred_map.get(i, 67)

        env.step_range_into_ptrs(0, total_games, chosen.data_ptr(), True, ptrs)
        dones = buf["dones"].tolist()
        winners = buf["winners"].tolist()
        for i in range(total_games):
            if dones[i] and not finished[i]:
                finished[i] = True
                if winners[i] == (i % 2):
                    outcomes[i] = 1.0
                elif winners[i] > 1:
                    outcomes[i] = 0.5
                else:
                    outcomes[i] = 0.0

    a_wins = sum(1 for o in outcomes if o == 1.0)
    a_losses = sum(1 for o in outcomes if o == 0.0)
    draws = total_games - a_wins - a_losses
    pair_means = [0.5 * (outcomes[2 * k] + outcomes[2 * k + 1]) for k in range(num_pairs)]
    a_2_0 = sum(1 for pm in pair_means if pm == 1.0)
    a_0_2 = sum(1 for pm in pair_means if pm == 0.0)
    split_1_1 = num_pairs - a_2_0 - a_0_2
    a_score = sum(pair_means) / num_pairs
    ci_lo, ci_hi = paired_score_ci_95(pair_means)

    pa_flat: list[float] = []
    ya_flat: list[float] = []
    pb_flat: list[float] = []
    yb_flat: list[float] = []
    for i in range(total_games):
        if not finished[i]:
            continue
        ya = outcomes[i]
        yb = 1.0 - ya
        pa_flat.extend(preds_a_game[i])
        ya_flat.extend([ya] * len(preds_a_game[i]))
        pb_flat.extend(preds_b_game[i])
        yb_flat.extend([yb] * len(preds_b_game[i]))
    brier_a, ece_a = compute_brier_ece(pa_flat, ya_flat)
    brier_b, ece_b = compute_brier_ece(pb_flat, yb_flat)

    return ArenaPoolResult(
        pool=pool_label,
        num_pairs=num_pairs,
        total_games=total_games,
        a_wins=a_wins,
        a_losses=a_losses,
        draws=draws,
        a_score=a_score,
        paired_score_ci_95=(ci_lo, ci_hi),
        elo_delta=elo_delta_from_score(a_score),
        paired_elo_ci_95=(elo_delta_from_score(ci_lo), elo_delta_from_score(ci_hi)),
        a_2_0=a_2_0,
        split_1_1=split_1_1,
        a_0_2=a_0_2,
        brier_a=brier_a,
        ece_a=ece_a,
        brier_b=brier_b,
        ece_b=ece_b,
        on_policy_q_minus_v=markout_val,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched CUDA paired-mirror Arena (0-sim, v6/v7/v9)")
    parser.add_argument("--ckpt-a", type=str, default="", help="Side A safetensors checkpoint")
    parser.add_argument("--ckpt-b", type=str, default="", help="Side B safetensors checkpoint")
    parser.add_argument(
        "--pools",
        type=str,
        default="../decks/meta.toml,../decks/live_meta.toml,../decks/community.toml",
        help="Comma-separated TOML deck pools",
    )
    parser.add_argument("--games", type=int, default=1024, help="Games per pool")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--roll-dice-count",
        type=int,
        default=8,
        help="Perturbed-rules initial roll dice count per round (1..16, default 8)",
    )
    parser.add_argument("--markout-sample", type=int, default=-1, help="Prefix roots for 1-ply Q-V markout (-1=auto)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="", help="Optional JSON output path")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke with random v6/v7 nets")
    args = parser.parse_args()

    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    if args.smoke:
        net_a: EvalNet = RetaimNet(RetaimNetConfig(d_model=64, n_heads=4, n_layers=2)).to(device).eval()
        net_b: EvalNet = RetaimNetV7(RetaimNetV7Config(d_model=64, n_heads=4, n_layers=2)).to(device).eval()
        arch_a, arch_b = "smoke-v6", "smoke-v7"
        pools = ["../decks/meta.toml"]
        num_games = 16
        max_steps = 64
        markout_sample = 16 if args.markout_sample < 0 else args.markout_sample
    else:
        if not args.ckpt_a or not args.ckpt_b:
            parser.error("--ckpt-a and --ckpt-b are required unless --smoke is passed")
        net_a, arch_a = load_eval_net(args.ckpt_a, device)
        net_b, arch_b = load_eval_net(args.ckpt_b, device)
        pools = [p.strip() for p in args.pools.split(",") if p.strip()]
        num_games = args.games
        max_steps = 512
        markout_sample = 64 if args.markout_sample < 0 else args.markout_sample

    results: list[dict[str, Any]] = []
    for p in pools:
        res = run_cuda_arena_pool(
            net_a,
            net_b,
            device,
            p,
            Path(p).stem,
            num_games=num_games,
            seed=args.seed,
            amp_dtype=amp_dtype,
            max_steps=max_steps,
            markout_sample=markout_sample,
            roll_dice_count=args.roll_dice_count,
        )
        qv_str = f"{res.on_policy_q_minus_v:+.4f}" if res.on_policy_q_minus_v is not None else "None"
        print(
            f"[cuda_arena] pool={res.pool} ({arch_a} vs {arch_b}) "
            f"{res.a_wins}W-{res.a_losses}L-{res.draws}D "
            f"score={res.a_score*100:.2f}% elo={res.elo_delta:+.1f} "
            f"[{res.paired_elo_ci_95[0]:+.1f}, {res.paired_elo_ci_95[1]:+.1f}] "
            f"pairs={res.a_2_0}-{res.split_1_1}-{res.a_0_2} "
            f"brier=({res.brier_a},{res.brier_b}) ece=({res.ece_a},{res.ece_b}) q-v={qv_str}"
        )
        results.append(res.__dict__)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"arch_a": arch_a, "arch_b": arch_b, "pools": results}, indent=2))


if __name__ == "__main__":
    main()
