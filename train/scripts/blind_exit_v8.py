# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase B0/B3 Blind `SoTree` Expert Iteration (`blind_exit_v8.py`) for `RetaimNet` (v6/v8), `RetaimNetV7` (v7), and `RetaimNetV9` (v9).

Key design invariants:
- **Zero hidden-info leak**: Collects self-play data strictly through `PyBatchBlindSearch`
  (`blind_opp_deck = True`, `evidence = None`; public board/history extraction only).
- **Zero pure-BF16 drift**: Shadow `infer_net` and frozen `anchor_net` stay in FP32 and run
  under `torch.amp.autocast("cuda", dtype=amp_dtype)`.
- **Unbiased value calibration**: Uses `DeferredMcBuffer` with exact-MC episode labels `z_mc`
  (zero truncation survival bias, zero self-bootstrap), training `v_oracle_logits` (HL-Gauss on
  `alpha_mc * (2*z_mc - 1) + (1 - alpha_mc) * v_mix`), `oracle_win_logit` (BCE on `z_mc`), and
  `p_win_logit` (BCE on `0.5 * z_mc + 0.5 * sg(sigmoid(oracle_win_logit))`).
- **MCTS-compatible sharpness**: `pi_exit` Gumbel completed-Q CE (only on `learner_mask & policy_valid`),
  `beta_anchor=0.20` KL anchor to frozen `init_from`, `ent_coef>=0.004`, 50% frozen anchor opponent,
  and per-generation `cuda_arena` promotion gate.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import run_cuda_arena_pool
from retaim_train.deferred_mc import DeferredMcBuffer
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
    RetaimNet,
    RetaimNetConfig,
    export_safetensors,
    load_and_verify_safetensors,
)
from retaim_train.model_v7 import (
    ARCH_V7_NAME,
    RetaimNetV7,
    RetaimNetV7Config,
    adt_mode_entropy,
    export_safetensors_v7,
    load_and_verify_safetensors_v7,
)
from retaim_train.model_v9 import (
    _TRAIN_ONLY_EXPORT_PREFIXES,
    ARCH_V9_NAME,
    MY_DECK_SLOTS,
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
    invert_radial_soft_cap,
    load_and_verify_safetensors_v9,
)
from retaim_train.pfsp import copy_state_into_net_
from retaim_train.train import (
    GLOBAL_GRAD_CLIP_NORM,
    V7_ADT_ENT_COEF,
    _build_blended_deck_toml,
    _resolve_deck_spec,
)

EvalNet = RetaimNet | RetaimNetV7 | RetaimNetV9
EvalNetConfig = RetaimNetConfig | RetaimNetV7Config | RetaimNetV9Config

HL_VMIN = float(native.HL_VMIN)
HL_VMAX = float(native.HL_VMAX)
ROOT_BELIEF_STRIDE = int(native.ROOT_BELIEF_STRIDE)
LEAVES_STRIDE = int(native.LEAVES_STRIDE)


@dataclass
class BlindExitConfig:
    init_from: str | None = None
    out: str = "../checkpoints/pt_bw_d384_l6_v8_blind_exit"
    arch: str = "v6"  # used when init_from is None (e.g., --smoke)
    decks: str | None = "decks/universal_v6.toml"
    blend_decks: str | None = None
    blend_ratio: float = 0.0
    eval_pools: str = "decks/meta.toml,decks/live_meta.toml,decks/community.toml"
    eval_games: int = 512
    mix_random: float = 0.05
    mutate_ratio: float = 0.15
    num_envs: int = 256
    rollout_steps: int = 64
    warmup_steps: int = 128
    num_worlds: int = 8
    sims_per_world: int = 32
    max_considered_actions: int = 8
    c_puct: float = 1.5
    c_scale: float = 5.0
    max_lethal_depth: int = 5
    anchor_opp_ratio: float = 0.50
    num_workers: int = 64
    sample_temp: float = 1.0
    gens: int = 8
    epochs: int = 2
    minibatch: int = 4096
    lr: float = 3e-5
    min_lr_ratio: float = 0.25
    warmup_gens: int = 1
    weight_decay: float = 1e-2
    alpha_mc: float = 1.0
    beta_anchor: float = 0.20
    ent_coef: float = 0.004
    vf_coef: float = 0.18
    belief_coef: float = 0.25
    ema_decay: float = 0.90
    max_abs_qv_gate: float = 0.035
    max_ece_gate: float = 0.035
    markout_sample: int = 1024
    keep_last: int = 3
    compile_mode: str = "default"  # "none" | "default"
    precision: str = "bf16"  # "bf16" | "f16" | "f32"
    attn_backend: str = "hybrid"
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    ffn_mult: int = 3
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    seed: int = 42
    smoke: bool = False


def infer_config_from_safetensors(path: str | Path, attn_backend: str) -> EvalNetConfig:
    """Read `RetaimNetConfig` (`v6`/`v8`), `RetaimNetV7Config` (`v7`), or `RetaimNetV9Config` (`v9`) metadata."""
    p = Path(path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if not meta:
        raise ValueError(f"Checkpoint {p} is missing safetensors metadata")

    def _b(key: str, default: bool) -> bool:
        val = meta.get(key)
        return default if val is None else val.strip().lower() == "true"

    def _i(key: str, default: int) -> int:
        val = meta.get(key)
        return default if val is None else int(val)

    def _f(key: str, default: float) -> float:
        val = meta.get(key)
        return default if val is None else float(val)

    arch = meta.get("arch", "")
    use_relu_sq = _b("use_relu_sq", _b("relu_sq", True))
    if arch == ARCH_V9_NAME:
        defaults9 = RetaimNetV9Config()
        sv9 = _i("schema_version", 9)
        if sv9 != 9:
            raise ValueError(
                f"blind_exit_v8 supports schema_version==9 only (PyBatchBlindSearch emits v9 priv_dim), got {sv9}"
            )
        use_v10_bus9 = meta.get("gts_bus_prefix_hash") == str(native.GTS_BUS_V10_PREFIX_HASH_HEX)
        return RetaimNetV9Config(
            d_model=_i("d_model", 384),
            n_heads=_i("n_heads", _i("heads", defaults9.n_heads)),
            n_layers=_i("n_layers", _i("layers", defaults9.n_layers)),
            use_relu_sq=use_relu_sq,
            ffn_mult=_i("ffn_mult", defaults9.ffn_mult),
            actor_h3_blocks=_i("actor_h3_blocks", defaults9.actor_h3_blocks),
            critic_h3_blocks=_i("critic_h3_blocks", defaults9.critic_h3_blocks),
            attn_backend=attn_backend,
            use_gts_ir_net=_b("use_gts_ir_net", defaults9.use_gts_ir_net),
            use_block_attnres=_b("use_block_attnres", defaults9.use_block_attnres),
            attnres_groups=_i("attnres_groups", defaults9.attnres_groups),
            use_full_bus96=_b("use_full_bus96", defaults9.use_full_bus96),
            use_r0_deck_compiler=_b("use_r0_deck_compiler", defaults9.use_r0_deck_compiler),
            use_adt_modes=_b("use_adt_modes", defaults9.use_adt_modes),
            use_sheaf_equip=_b("use_sheaf_equip", defaults9.use_sheaf_equip),
            use_simple_deck_pool=_b("use_simple_deck_pool", defaults9.use_simple_deck_pool),
            use_isotropic_96=_b("use_isotropic_96", defaults9.use_isotropic_96),
            use_peri_ln=_b("use_peri_ln", defaults9.use_peri_ln),
            bus_channels=_i("bus_channels", defaults9.bus_channels),
            r0_d_model=_i("r0_d_model", defaults9.r0_d_model),
            r0_n_heads=_i("r0_n_heads", defaults9.r0_n_heads),
            r0_n_layers=_i("r0_n_layers", defaults9.r0_n_layers),
            adt_num_modes=_i("adt_num_modes", defaults9.adt_num_modes),
            id_soft_cap_radius=_f("id_soft_cap_radius", defaults9.id_soft_cap_radius),
            deck_dropout=0.0,
            use_critic_opp_hand=False,
            schema_version=sv9,
            use_v10_bus_tables=use_v10_bus9,
        )
    if arch == ARCH_V7_NAME or "v7" in arch:
        defaults = RetaimNetV7Config()
        return RetaimNetV7Config(
            d_model=_i("d_model", 384),
            n_heads=_i("n_heads", _i("heads", defaults.n_heads)),
            n_layers=_i("n_layers", _i("layers", defaults.n_layers)),
            use_relu_sq=use_relu_sq,
            ffn_mult=_i("ffn_mult", defaults.ffn_mult),
            actor_h3_blocks=_i("actor_h3_blocks", defaults.actor_h3_blocks),
            critic_h3_blocks=_i("critic_h3_blocks", defaults.critic_h3_blocks),
            id_dropout=0.0,
            attn_backend=attn_backend,
            use_sheaf_bus=_b("use_sheaf_bus", defaults.use_sheaf_bus),
            use_r0_hypernet=_b("use_r0_hypernet", defaults.use_r0_hypernet),
            use_sheaf_sdpa=_b("use_sheaf_sdpa", defaults.use_sheaf_sdpa),
            use_mini_evoformer=_b("use_mini_evoformer", defaults.use_mini_evoformer),
            use_adt_modes=_b("use_adt_modes", defaults.use_adt_modes),
            use_structured_heads=_b("use_structured_heads", defaults.use_structured_heads),
            bus_channels=_i("bus_channels", defaults.bus_channels),
            r0_d_model=_i("r0_d_model", defaults.r0_d_model),
            r0_n_heads=_i("r0_n_heads", defaults.r0_n_heads),
            r0_n_layers=_i("r0_n_layers", defaults.r0_n_layers),
            pair_dim=_i("pair_dim", defaults.pair_dim),
            adt_num_modes=_i("adt_num_modes", defaults.adt_num_modes),
        )
    return RetaimNetConfig(
        d_model=_i("d_model", 384),
        n_heads=_i("n_heads", _i("heads", 6)),
        n_layers=_i("n_layers", _i("layers", 6)),
        use_relu_sq=use_relu_sq,
        ffn_mult=_i("ffn_mult", 3),
        actor_h3_blocks=_i("actor_h3_blocks", 0),
        critic_h3_blocks=_i("critic_h3_blocks", 1),
        id_dropout=0.0,
        attn_backend=attn_backend,
        use_critic_opp_hand=False,
    )


def _build_net(net_cfg: EvalNetConfig, device: torch.device) -> EvalNet:
    if isinstance(net_cfg, RetaimNetV9Config):
        return RetaimNetV9(net_cfg).to(device)
    if isinstance(net_cfg, RetaimNetV7Config):
        return RetaimNetV7(net_cfg).to(device)
    return RetaimNet(net_cfg).to(device)


def _load_ckpt(
    path: str | Path, net_cfg: EvalNetConfig, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    if isinstance(net_cfg, RetaimNetV9Config):
        return load_and_verify_safetensors_v9(path, net_cfg, device=device, strict_meta=True)
    if isinstance(net_cfg, RetaimNetV7Config):
        return load_and_verify_safetensors_v7(path, net_cfg, device=device), {}
    return load_and_verify_safetensors(path, net_cfg, device=device), {}


def _export_ckpt(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    net_cfg: EvalNetConfig,
    dtype: torch.dtype = torch.float32,
) -> None:
    if isinstance(net_cfg, RetaimNetV9Config):
        export_safetensors_v9(state_dict, path, net_cfg, dtype=dtype, bake_serving=True)
    elif isinstance(net_cfg, RetaimNetV7Config):
        export_safetensors_v7(state_dict, path, net_cfg, dtype=dtype)
    else:
        export_safetensors(state_dict, path, net_cfg, dtype=dtype)


def _build_adamw_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed" not in name.lower():
            decay.append(param)
        else:
            no_decay.append(param)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _select_best_passing_variant(
    variants: dict[str, dict[str, Any]],
    best_elo: float,
    max_abs_qv_gate: float,
    max_ece_gate: float,
) -> str | None:
    """Return the variant name (`'raw'` / `'ema'`) passing all gates with highest `mean_elo > best_elo`."""
    chosen: str | None = None
    chosen_key: tuple[float, float] | None = None
    for name, stats in variants.items():
        if stats["missing_ece"]:
            continue
        if not all(math.isfinite(float(stats[k])) for k in ("mean_elo", "max_abs_qv", "max_ece")):
            continue
        if stats["max_abs_qv"] > max_abs_qv_gate or stats["max_ece"] > max_ece_gate:
            continue
        if stats["mean_elo"] <= best_elo:
            continue
        key = (float(stats["mean_elo"]), -float(stats["max_ece"]))
        if chosen_key is None or key > chosen_key:
            chosen = name
            chosen_key = key
    return chosen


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
    return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)


def _sample_masked_action(log_probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sample strictly legal actions from masked log-probs (fallback to first legal on any edge case)."""
    lp = torch.where(mask > 0.5, log_probs.float(), torch.full_like(log_probs.float(), -1e9))
    g = -torch.log(-torch.log(torch.rand_like(lp).clamp_min(1e-6)))
    acts = (lp + g).argmax(dim=1).to(torch.int32)
    return acts


def alloc_search_io(max_batch: int, pin: bool) -> tuple[dict[str, torch.Tensor], native.SearchIoPtrs]:
    kw = {"pin_memory": pin}
    bufs = {
        "in_obs": torch.empty((max_batch, ACTOR_OBS_DIM), dtype=torch.float32, **kw),
        "in_tok": torch.empty((max_batch, NUM_ENTITY_TOKENS), dtype=torch.int32, **kw),
        "in_eq": torch.empty((max_batch, CHAR_EQUIP_SLOTS), dtype=torch.int32, **kw),
        "in_my_deck": torch.empty((max_batch, MY_DECK_SLOTS), dtype=torch.int32, **kw),
        "in_mask": torch.empty((max_batch, ACTION_SPACE_SIZE), dtype=torch.float32, **kw),
        "out_root": torch.empty((max_batch, ROOT_BELIEF_STRIDE), dtype=torch.float32, **kw),
        "out_leaves": torch.empty((max_batch, LEAVES_STRIDE), dtype=torch.float32, **kw),
        "out_anchor_act": torch.empty((max_batch,), dtype=torch.int32, **kw),
    }
    ptrs = native.SearchIoPtrs(
        max_batch,
        bufs["in_obs"].data_ptr(),
        bufs["in_tok"].data_ptr(),
        bufs["in_eq"].data_ptr(),
        bufs["in_mask"].data_ptr(),
        bufs["out_root"].data_ptr(),
        bufs["out_leaves"].data_ptr(),
        bufs["out_anchor_act"].data_ptr(),
        bufs["in_my_deck"].data_ptr(),
    )
    return bufs, ptrs


def alloc_step_out(num_envs: int) -> tuple[dict[str, torch.Tensor], native.SearchStepOutPtrs]:
    bufs = {
        "obs": torch.empty((num_envs, ACTOR_OBS_DIM), dtype=torch.float32),
        "tok": torch.empty((num_envs, NUM_ENTITY_TOKENS), dtype=torch.int32),
        "eq": torch.empty((num_envs, CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "my_deck": torch.empty((num_envs, MY_DECK_SLOTS), dtype=torch.int32),
        "priv": torch.empty((num_envs, PRIVILEGED_DIM), dtype=torch.float32),
        "mask": torch.empty((num_envs, ACTION_SPACE_SIZE), dtype=torch.float32),
        "pi_exit": torch.empty((num_envs, ACTION_SPACE_SIZE), dtype=torch.float32),
        "v_mix": torch.empty((num_envs,), dtype=torch.float32),
        "policy_valid": torch.empty((num_envs,), dtype=torch.float32),
        "learner_mask": torch.empty((num_envs,), dtype=torch.float32),
        "sp_mask": torch.empty((num_envs,), dtype=torch.float32),
        "actors": torch.empty((num_envs,), dtype=torch.uint8),
        "actions": torch.empty((num_envs,), dtype=torch.int32),
        "dones": torch.empty((num_envs,), dtype=torch.uint8),
        "winners": torch.empty((num_envs,), dtype=torch.uint8),
        "rounds": torch.empty((num_envs,), dtype=torch.uint16),
    }
    ptrs = native.SearchStepOutPtrs(
        bufs["obs"].data_ptr(),
        bufs["tok"].data_ptr(),
        bufs["eq"].data_ptr(),
        bufs["priv"].data_ptr(),
        bufs["mask"].data_ptr(),
        bufs["pi_exit"].data_ptr(),
        bufs["v_mix"].data_ptr(),
        bufs["policy_valid"].data_ptr(),
        bufs["learner_mask"].data_ptr(),
        bufs["sp_mask"].data_ptr(),
        bufs["actors"].data_ptr(),
        bufs["actions"].data_ptr(),
        bufs["dones"].data_ptr(),
        bufs["winners"].data_ptr(),
        bufs["rounds"].data_ptr(),
        bufs["my_deck"].data_ptr(),
    )
    return bufs, ptrs


def _compute_in_rollout_z_mc(
    h_actors: torch.Tensor, h_dones: torch.Tensor, h_winners: torch.Tensor
) -> torch.Tensor:
    """Compute exact per-step MC outcome `z_mc` (`1.0` win, `0.0` loss, `0.5` draw) for completed episodes."""
    t_steps, n = h_actors.shape
    z_out = torch.zeros((t_steps, n), dtype=torch.float32)
    cur_win = torch.full((n,), -1, dtype=torch.int16)
    for t in range(t_steps - 1, -1, -1):
        d = h_dones[t] != 0
        if bool(d.any().item()):
            w = h_winners[t].to(torch.int16)
            cur_win = torch.where(d, w, cur_win)
        valid = cur_win >= 0
        if bool(valid.any().item()):
            is_draw = cur_win > 1
            act = h_actors[t].to(torch.int16)
            val = torch.where(is_draw, torch.full_like(z_out[t], 0.5), (act == cur_win).float())
            z_out[t] = torch.where(valid, val, z_out[t])
    return z_out


def _compute_gen_lr(gen: int, cfg: BlindExitConfig) -> float:
    if cfg.gens <= 1:
        return cfg.lr
    if gen < cfg.warmup_gens:
        return cfg.lr * float(gen + 1) / float(max(1, cfg.warmup_gens))
    progress = float(gen - cfg.warmup_gens) / float(max(1, cfg.gens - cfg.warmup_gens - 1))
    progress = max(0.0, min(1.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def _compute_exit_loss(
    model: EvalNet,
    anchor_net: EvalNet,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    priv: torch.Tensor,
    mask: torch.Tensor,
    pi_exit: torch.Tensor,
    v_mix: torch.Tensor,
    pol_valid: torch.Tensor,
    lm: torch.Tensor,
    sp: torch.Tensor,
    z_mc: torch.Tensor,
    mc_grounded: torch.Tensor,
    belief_col_w: torch.Tensor,
    cfg: BlindExitConfig,
    amp_dtype: torch.dtype | None,
    in_mc_weight: float = 1.0,
    my_deck: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    use_amp = amp_dtype is not None and obs.is_cuda
    is_v9 = isinstance(model, RetaimNetV9)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        if is_v9:
            anchor_lp, _ = anchor_net.forward_policy(obs, tok, eq, mask, my_deck_ids=my_deck)  # type: ignore[call-arg]
        else:
            anchor_lp, _ = anchor_net.forward_policy(obs, tok, eq, mask)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        if is_v9:
            out = model.forward_all(obs, tok, eq, priv, mask, my_deck_ids=my_deck)
        else:
            out = model.forward_all(obs, tok, eq, priv, mask)

    safe_lp = torch.where(mask > 0.5, out.log_probs.float(), torch.zeros_like(out.log_probs.float()))
    probs = torch.where(mask > 0.5, torch.exp(safe_lp), torch.zeros_like(safe_lp))
    pi_tgt = torch.where(mask > 0.5, pi_exit.float().clamp_min(0.0), torch.zeros_like(safe_lp))
    pi_tgt = pi_tgt / pi_tgt.sum(dim=1, keepdim=True).clamp_min(1e-8)

    # 1. Policy CE strictly on `learner_mask & policy_valid`.
    pol_m = lm * pol_valid
    pol_d = pol_m.sum().clamp_min(1.0)
    ce_row = -(pi_tgt * safe_lp).sum(dim=1)
    pi_loss = (ce_row * pol_m).sum() / pol_d

    # 2. Anchor KL + entropy regularization on `learner_mask`.
    lm_d = lm.sum().clamp_min(1.0)
    safe_alp = torch.where(mask > 0.5, anchor_lp.float(), torch.zeros_like(safe_lp))
    kl_row = (probs * (safe_lp - safe_alp)).sum(dim=1)
    anchor_kl = (kl_row * lm).sum() / lm_d
    ent_row = -(probs * safe_lp).sum(dim=1)
    entropy = (ent_row * lm).sum() / lm_d

    # 3. Value losses strictly on `sp_mask & mc_grounded` (zero self-bootstrap, zero truncation bias).
    vm = sp * mc_grounded
    vd = vm.sum().clamp_min(1.0)
    v_target = (cfg.alpha_mc * (2.0 * z_mc - 1.0) + (1.0 - cfg.alpha_mc) * v_mix).clamp(HL_VMIN, HL_VMAX)
    hl_tgt = hl_gauss_targets_torch(v_target)
    v_log_probs = F.log_softmax(out.v_oracle_logits.float(), dim=1)
    v_hl_loss = (-(hl_tgt * v_log_probs).sum(dim=1) * vm).sum() / vd * in_mc_weight
    v_ow_loss = (
        F.binary_cross_entropy_with_logits(out.oracle_win_logit.float(), z_mc.float(), reduction="none") * vm
    ).sum() / vd * in_mc_weight
    pw_tgt = 0.5 * z_mc.float() + 0.5 * torch.sigmoid(out.oracle_win_logit.detach().float())
    v_pw_loss = (
        F.binary_cross_entropy_with_logits(out.p_win_logit.float(), pw_tgt, reduction="none") * vm
    ).sum() / vd * in_mc_weight
    val_loss = v_hl_loss + 0.5 * v_ow_loss + v_pw_loss

    # 4. Permutation-invariant 3-part Belief Head loss on `learner_mask` (matches `train.py` & `encoder.rs` verbatim!).
    priv_f32 = priv.float()
    h_32 = F.smooth_l1_loss(out.belief_pred[:, :32].float(), priv_f32[:, :32], beta=1.0, reduction="none")
    dice_bag_row = (h_32 * belief_col_w).sum(dim=1)
    bucket_row = F.binary_cross_entropy_with_logits(
        out.belief_pred[:, 32:].float(), priv_f32[:, 32:], reduction="none"
    ).mean(dim=1)
    belief_loss = ((dice_bag_row + bucket_row) * lm).sum() / lm_d

    total_loss = (
        pi_loss
        + cfg.beta_anchor * anchor_kl
        - cfg.ent_coef * entropy
        + cfg.vf_coef * val_loss
        + cfg.belief_coef * belief_loss
    )
    metrics = {
        "loss": float(total_loss.detach().item()),
        "pi_ce": float(pi_loss.detach().item()),
        "anchor_kl": float(anchor_kl.detach().item()),
        "ent": float(entropy.detach().item()),
        "v_hl": float(v_hl_loss.detach().item()),
        "v_ow": float(v_ow_loss.detach().item()),
        "v_pw": float(v_pw_loss.detach().item()),
        "belief": float(belief_loss.detach().item()),
    }
    mode_probs = getattr(out, "mode_probs", None)
    if mode_probs is not None:
        adt_ent = adt_mode_entropy(mode_probs.float()).mean()
        total_loss = total_loss - V7_ADT_ENT_COEF * adt_ent
        metrics["adt_ent"] = float(adt_ent.detach().item())
        metrics["loss"] = float(total_loss.detach().item())
    return total_loss, metrics


def preflight_search_policy_parity(
    infer_net: torch.nn.Module,
    *,
    is_v9: bool,
    device: torch.device,
    tol: float = 1e-4,
) -> float:
    """G3 preflight: verify `forward_search` log-probs match `forward_policy` within `tol`."""
    was_training = infer_net.training
    infer_net.eval()
    try:
        bsz = 2
        gen = torch.Generator(device="cpu").manual_seed(20261227)
        obs = (torch.randn((bsz, ACTOR_OBS_DIM), generator=gen, dtype=torch.float32) * 0.2).to(device)
        tok = torch.randint(1, 64, (bsz, NUM_ENTITY_TOKENS), generator=gen, dtype=torch.int32, device="cpu").to(device)
        eq = torch.randint(1, 32, (bsz, CHAR_EQUIP_SLOTS), generator=gen, dtype=torch.int32, device="cpu").to(device)
        # Exercise partial legal action masking (alternating legal/illegal slots).
        mask = torch.zeros((bsz, ACTION_SPACE_SIZE), dtype=torch.float32, device=device)
        mask[:, ::2] = 1.0
        with torch.no_grad():
            if is_v9:
                md = torch.randint(1, 64, (bsz, MY_DECK_SLOTS), generator=gen, dtype=torch.int32, device="cpu").to(device)
                lp_search, _ = infer_net.forward_search(obs, tok, eq, mask, my_deck_ids=md)  # type: ignore[operator]
                lp_policy, _ = infer_net.forward_policy(obs, tok, eq, mask, my_deck_ids=md)  # type: ignore[operator]
            else:
                lp_search, _ = infer_net.forward_search(obs, tok, eq, mask)  # type: ignore[operator]
                lp_policy, _ = infer_net.forward_policy(obs, tok, eq, mask)  # type: ignore[operator]
            max_diff = float((lp_search.float() - lp_policy.float()).abs().max().item())
        if not math.isfinite(max_diff) or max_diff >= tol:
            raise RuntimeError(
                f"blind_exit preflight failed: max|forward_search_lp - forward_policy_lp|={max_diff:.6e} >= {tol:.1e}"
            )
        return max_diff
    finally:
        infer_net.train(was_training)


def run_blind_exit(cfg: BlindExitConfig) -> dict[str, Any]:
    if cfg.compile_mode not in ("none", "default"):
        raise ValueError(f"--compile must be 'none' or 'default', got {cfg.compile_mode!r}")

    if cfg.smoke:
        cfg = copy.copy(cfg)
        cfg.num_envs = 8
        cfg.rollout_steps = 16
        cfg.warmup_steps = 8
        cfg.num_worlds = 2
        cfg.sims_per_world = 4
        cfg.max_considered_actions = 4
        cfg.max_lethal_depth = 3
        cfg.num_workers = 4
        cfg.gens = 2
        cfg.epochs = 1
        cfg.minibatch = 64
        cfg.eval_games = 0
        cfg.compile_mode = "none"
        cfg.precision = "f32"
        cfg.d_model = 64
        cfg.n_heads = 4
        cfg.n_layers = 2
        cfg.ffn_mult = 2
        cfg.markout_sample = 32
        cfg.decks = "decks/meta.toml"

    device = torch.device("cuda" if (torch.cuda.is_available() and not cfg.smoke) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = (
        {"bf16": torch.bfloat16, "f16": torch.float16, "f32": None}[cfg.precision]
        if use_cuda
        else None
    )
    torch.manual_seed(cfg.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(cfg.seed)

    if cfg.init_from is not None:
        net_cfg = infer_config_from_safetensors(cfg.init_from, attn_backend=cfg.attn_backend)
        sd, ckpt_meta = _load_ckpt(cfg.init_from, net_cfg, device=device)
    else:
        if not cfg.smoke:
            raise ValueError("--init-from is required unless --smoke is passed")
        smoke_attn = "math" if not use_cuda else cfg.attn_backend
        if cfg.arch == "v9":
            net_cfg = RetaimNetV9Config(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_layers=cfg.n_layers,
                ffn_mult=2,
                actor_h3_blocks=cfg.actor_h3_blocks,
                critic_h3_blocks=cfg.critic_h3_blocks,
                attn_backend=smoke_attn,
                use_gts_ir_net=False,
                use_block_attnres=False,
                id_soft_cap_radius=1.5,
                deck_dropout=0.0,
                use_critic_opp_hand=False,
            )
        elif cfg.arch == "v7":
            net_cfg = RetaimNetV7Config.v7_locked(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_layers=cfg.n_layers,
                ffn_mult=cfg.ffn_mult,
                actor_h3_blocks=cfg.actor_h3_blocks,
                critic_h3_blocks=cfg.critic_h3_blocks,
                id_dropout=0.0,
                attn_backend=smoke_attn,
            )
        else:
            net_cfg = RetaimNetConfig(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_layers=cfg.n_layers,
                ffn_mult=cfg.ffn_mult,
                actor_h3_blocks=cfg.actor_h3_blocks,
                critic_h3_blocks=cfg.critic_h3_blocks,
                id_dropout=0.0,
                attn_backend=smoke_attn,
                use_critic_opp_hand=False,
            )
        sd, ckpt_meta = None, {}

    is_v9 = isinstance(net_cfg, RetaimNetV9Config)
    model = _build_net(net_cfg, device)
    infer_net = _build_net(net_cfg, device).eval()
    anchor_net = _build_net(net_cfg, device).eval()
    if is_v9 and getattr(model, "gts_encoder", None) is not None:
        raise RuntimeError(
            "blind_exit_v8 requires baked Arm-B v9 (use_gts_ir_net=False); refusing random gts_encoder"
        )
    if sd is not None:
        if is_v9:
            incompat = model.load_state_dict(sd, strict=False)
            bad_missing = [
                k
                for k in incompat.missing_keys
                if not any(k.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES)
            ]
            if bad_missing or incompat.unexpected_keys:
                raise RuntimeError(
                    f"v9 load mismatch for {cfg.init_from}: missing={bad_missing}, unexpected={incompat.unexpected_keys}"
                )
            if ckpt_meta.get("id_emb_baked") == "true" and net_cfg.id_soft_cap_radius > 0.0:
                with torch.no_grad():
                    model.id_emb.weight.copy_(
                        invert_radial_soft_cap(model.id_emb.weight, net_cfg.id_soft_cap_radius)
                    )
            model._id_emb_baked = False
            infer_net._id_emb_baked = False
            anchor_net._id_emb_baked = False
        else:
            model.load_state_dict(sd, strict=True)
    # Keep shadow nets (`infer_net`, `anchor_net`) strictly FP32 + `autocast(amp_dtype)` to avoid BF16 drift.
    copy_state_into_net_(infer_net, {k: v.detach() for k, v in model.named_parameters()})
    copy_state_into_net_(anchor_net, {k: v.detach() for k, v in model.named_parameters()})
    for p in infer_net.parameters():
        p.requires_grad_(False)
    for p in anchor_net.parameters():
        p.requires_grad_(False)
    preflight_search_policy_parity(infer_net, is_v9=is_v9, device=device)

    ema_params = [p.detach().float().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(
        _build_adamw_param_groups(model, cfg.weight_decay), lr=cfg.lr, fused=use_cuda
    )

    if cfg.compile_mode == "default" and use_cuda:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)

    def _root_raw(o, t, e, m, md):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
            if is_v9:
                lp, val, bel = infer_net.forward_search_with_belief(o, t, e, m, my_deck_ids=md)  # type: ignore[call-arg]
            else:
                lp, val, bel = infer_net.forward_search_with_belief(o, t, e, m)
            return torch.cat((lp.float(), val.float().unsqueeze(1), bel.float()), dim=1)

    def _leaf_raw(o, t, e, m, md):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
            if is_v9:
                lp, val = infer_net.forward_search(o, t, e, m, my_deck_ids=md)  # type: ignore[call-arg]
            else:
                lp, val = infer_net.forward_search(o, t, e, m)
            return torch.cat((lp.float(), val.float().unsqueeze(1)), dim=1)

    def _anchor_raw(o, t, e, m, md):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
            if is_v9:
                lp, _ = anchor_net.forward_policy(o, t, e, m, my_deck_ids=md)  # type: ignore[call-arg]
            else:
                lp, _ = anchor_net.forward_policy(o, t, e, m)
            return _sample_masked_action(lp, m)

    root_fn_t = torch.compile(_root_raw, mode="default") if (cfg.compile_mode == "default" and use_cuda) else _root_raw
    leaf_fn_t = torch.compile(_leaf_raw, mode="default") if (cfg.compile_mode == "default" and use_cuda) else _leaf_raw
    anchor_fn_t = torch.compile(_anchor_raw, mode="default") if (cfg.compile_mode == "default" and use_cuda) else _anchor_raw

    if not (0.0 <= cfg.blend_ratio <= 1.0):
        raise ValueError(f"--blend-ratio must be in [0.0, 1.0], got {cfg.blend_ratio}")
    if cfg.blend_decks and cfg.blend_ratio > 0.0:
        decks_resolved: str | None = _build_blended_deck_toml(
            cfg.decks, cfg.blend_decks, cfg.blend_ratio
        )
    else:
        decks_resolved = _resolve_deck_spec(cfg.decks) if cfg.decks else None
    search_env = native.PyBatchBlindSearch(
        cfg.num_envs,
        cfg.seed,
        decks_resolved,
        cfg.mix_random,
        cfg.mutate_ratio,
        cfg.num_worlds,
        cfg.sims_per_world,
        cfg.max_considered_actions,
        cfg.c_puct,
        cfg.c_scale,
        cfg.max_lethal_depth,
        cfg.anchor_opp_ratio,
        cfg.num_workers,
    )
    search_env.warmup_random(cfg.warmup_steps)

    max_batch = max(64, cfg.num_workers * 64)
    io_bufs, io_ptrs = alloc_search_io(max_batch, pin=use_cuda)
    step_bufs, step_ptrs = alloc_step_out(cfg.num_envs)
    deferred_buf = DeferredMcBuffer(cfg.num_envs)

    belief_col_w = torch.zeros((1, 32), device=device, dtype=torch.float32)
    belief_col_w[:, :8] = 1.0 / 8.0
    belief_col_w[:, 8:] = 1.0 / 24.0

    _GPU_BUCKETS = (16, 64, 256, 1024, 2048, 4096)

    def _bucket_size(bsz: int) -> int:
        if not use_cuda or cfg.compile_mode == "none":
            return bsz
        for bk in _GPU_BUCKETS:
            if bsz <= bk <= max_batch:
                return bk
        return max(max_batch, bsz)

    def _pad_and_copy(bsz: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bk = _bucket_size(bsz)
        if bk > bsz:
            io_bufs["in_obs"][bsz:bk].zero_()
            io_bufs["in_tok"][bsz:bk].zero_()
            io_bufs["in_eq"][bsz:bk].zero_()
            io_bufs["in_my_deck"][bsz:bk].zero_()
            io_bufs["in_mask"][bsz:bk].zero_()
            io_bufs["in_mask"][bsz:bk, 0] = 1.0
        return (
            io_bufs["in_obs"][:bk].to(device, non_blocking=use_cuda),
            io_bufs["in_tok"][:bk].to(device, non_blocking=use_cuda),
            io_bufs["in_eq"][:bk].to(device, non_blocking=use_cuda),
            io_bufs["in_mask"][:bk].to(device, non_blocking=use_cuda),
            io_bufs["in_my_deck"][:bk].to(device, non_blocking=use_cuda),
        )

    def eval_root_cb(bsz: int) -> None:
        o, t, e, m, md = _pad_and_copy(bsz)
        out = root_fn_t(o, t, e, m, md)[:bsz]
        io_bufs["out_root"][:bsz].copy_(out, non_blocking=False)

    def eval_leaves_cb(bsz: int) -> None:
        o, t, e, m, md = _pad_and_copy(bsz)
        out = leaf_fn_t(o, t, e, m, md)[:bsz]
        io_bufs["out_leaves"][:bsz].copy_(out, non_blocking=False)

    def eval_anchor_cb(bsz: int) -> None:
        o, t, e, m, md = _pad_and_copy(bsz)
        acts = anchor_fn_t(o, t, e, m, md)[:bsz]
        io_bufs["out_anchor_act"][:bsz].copy_(acts, non_blocking=False)

    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"{cfg.out}.metrics.jsonl")
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps({"type": "config", **asdict(cfg)}) + "\n")

    best_elo = 0.0
    best_gen = -1
    best_variant: str | None = None
    summary_rows: list[dict[str, Any]] = []

    for gen in range(cfg.gens):
        t_gen0 = time.perf_counter()
        cur_lr = _compute_gen_lr(gen, cfg)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        t_steps = cfg.rollout_steps
        n = cfg.num_envs
        h_obs = torch.empty((t_steps, n, ACTOR_OBS_DIM), dtype=torch.float32)
        h_tok = torch.empty((t_steps, n, NUM_ENTITY_TOKENS), dtype=torch.int32)
        h_eq = torch.empty((t_steps, n, CHAR_EQUIP_SLOTS), dtype=torch.int32)
        h_my_deck = torch.empty((t_steps, n, MY_DECK_SLOTS), dtype=torch.int32)
        h_priv = torch.empty((t_steps, n, PRIVILEGED_DIM), dtype=torch.float32)
        h_mask = torch.empty((t_steps, n, ACTION_SPACE_SIZE), dtype=torch.float32)
        h_pi = torch.empty((t_steps, n, ACTION_SPACE_SIZE), dtype=torch.float32)
        h_vmix = torch.empty((t_steps, n), dtype=torch.float32)
        h_pv = torch.empty((t_steps, n), dtype=torch.float32)
        h_lm = torch.empty((t_steps, n), dtype=torch.float32)
        h_sp = torch.empty((t_steps, n), dtype=torch.float32)
        h_actors = torch.empty((t_steps, n), dtype=torch.uint8)
        h_dones = torch.empty((t_steps, n), dtype=torch.uint8)
        h_winners = torch.empty((t_steps, n), dtype=torch.uint8)

        tot_games = 0
        tot_rounds = 0
        tot_pv = 0
        tot_lethal = 0
        tot_root_items = 0
        tot_leaf_items = 0
        tot_leaf_calls = 0
        t_roll0 = time.perf_counter()
        for t in range(t_steps):
            st = search_env.step_search_batch(
                cfg.sample_temp, eval_root_cb, eval_leaves_cb, eval_anchor_cb, io_ptrs, step_ptrs
            )
            h_obs[t].copy_(step_bufs["obs"])
            h_tok[t].copy_(step_bufs["tok"])
            h_eq[t].copy_(step_bufs["eq"])
            h_my_deck[t].copy_(step_bufs["my_deck"])
            h_priv[t].copy_(step_bufs["priv"])
            h_mask[t].copy_(step_bufs["mask"])
            h_pi[t].copy_(step_bufs["pi_exit"])
            h_vmix[t].copy_(step_bufs["v_mix"])
            h_pv[t].copy_(step_bufs["policy_valid"])
            h_lm[t].copy_(step_bufs["learner_mask"])
            h_sp[t].copy_(step_bufs["sp_mask"])
            h_actors[t].copy_(step_bufs["actors"])
            h_dones[t].copy_(step_bufs["dones"])
            h_winners[t].copy_(step_bufs["winners"])
            tot_games += int(st["completed_games"])
            tot_rounds += int(st["rounds_sum"])
            tot_pv += int(st["policy_valid_steps"])
            tot_lethal += int(st["lethal_steps"])
            tot_root_items += int(st["root_eval_items"])
            tot_leaf_items += int(st["leaf_eval_items"])
            tot_leaf_calls += int(st["leaf_eval_calls"])
        roll_s = time.perf_counter() - t_roll0

        # Ground completed episodes with exact MC labels (0% self-bootstrap, 0% truncation bias).
        in_z = _compute_in_rollout_z_mc(h_actors, h_dones, h_winners)
        in_g, def_ready, def_stats = deferred_buf.ingest_rollout(
            h_obs,
            h_tok,
            h_eq,
            h_priv,
            h_actors,
            h_sp,
            h_dones,
            h_winners,
            valid_env_mask=h_sp,
            my_deck=h_my_deck if is_v9 else None,
        )
        if def_stats["dropped_pending_steps"] > 0 or def_stats["dropped_ready_steps"] > 0:
            print(
                f"[warn] BlindExIt gen={gen + 1} deferred_mc dropped "
                f"pending={def_stats['dropped_pending_steps']} "
                f"ready={def_stats['dropped_ready_steps']} "
                f"(total pending={deferred_buf.dropped_pending_steps} "
                f"ready={deferred_buf.dropped_ready_steps})"
            )
        b_total = t_steps * n
        obs_f = h_obs.view(b_total, ACTOR_OBS_DIM)
        tok_f = h_tok.view(b_total, NUM_ENTITY_TOKENS)
        eq_f = h_eq.view(b_total, CHAR_EQUIP_SLOTS)
        md_f = h_my_deck.view(b_total, MY_DECK_SLOTS)
        priv_f = h_priv.view(b_total, PRIVILEGED_DIM)
        mask_f = h_mask.view(b_total, ACTION_SPACE_SIZE)
        pi_f = h_pi.view(b_total, ACTION_SPACE_SIZE)
        vmix_f = h_vmix.view(b_total)
        pv_f = h_pv.view(b_total)
        lm_f = h_lm.view(b_total)
        sp_f = h_sp.view(b_total)
        z_f = in_z.view(b_total)
        g_f = in_g.view(b_total)

        in_grounded_n = int((sp_f * g_f).sum().item())
        def_n = int(def_ready["z_mc"].shape[0]) if def_ready is not None else 0
        def_w = float(def_n) / float(in_grounded_n + def_n) if (in_grounded_n + def_n) > 0 else 0.0
        in_w = 1.0 - def_w

        # SGD epochs on collected generation.
        model.train()
        m_acc: dict[str, float] = {}
        m_cnt = 0
        t_opt0 = time.perf_counter()
        mb = min(cfg.minibatch, b_total)
        for _ in range(cfg.epochs):
            perm = torch.randperm(b_total)
            for s0 in range(0, b_total, mb):
                idx = perm[s0 : s0 + mb]
                opt.zero_grad(set_to_none=True)
                loss, met = _compute_exit_loss(
                    model, anchor_net,
                    obs_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    tok_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    eq_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    priv_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    mask_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    pi_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    vmix_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    pv_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    lm_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    sp_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    z_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    g_f.index_select(0, idx).to(device, non_blocking=use_cuda),
                    belief_col_w,
                    cfg,
                    amp_dtype,
                    in_mc_weight=in_w,
                    my_deck=(md_f.index_select(0, idx).to(device, non_blocking=use_cuda) if is_v9 else None),
                )
                loss.backward()
                if def_ready is not None and def_w > 0.0 and def_n > 0:
                    d_mb = min(max(1, mb // 4), def_n)
                    d_idx = torch.randint(0, def_n, (d_mb,))
                    d_obs = def_ready["obs"].index_select(0, d_idx).to(device, non_blocking=use_cuda)
                    d_tok = def_ready["tok"].index_select(0, d_idx).to(device, non_blocking=use_cuda)
                    d_eq = def_ready["eq"].index_select(0, d_idx).to(device, non_blocking=use_cuda)
                    d_priv = def_ready["priv"].index_select(0, d_idx).to(device, non_blocking=use_cuda)
                    d_z = def_ready["z_mc"].index_select(0, d_idx).to(device, non_blocking=use_cuda)
                    d_md = (
                        def_ready["my_deck"].index_select(0, d_idx).to(device, non_blocking=use_cuda)
                        if is_v9
                        else None
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
                        if is_v9:
                            d_vl, d_ow_l, d_pw_l = model.forward_value_and_win_heads(
                                d_obs, d_tok, d_eq, d_priv, my_deck_ids=d_md
                            )  # type: ignore[call-arg]
                        else:
                            d_vl, d_ow_l, d_pw_l = model.forward_value_and_win_heads(d_obs, d_tok, d_eq, d_priv)
                    d_v_tgt = (2.0 * d_z.float() - 1.0).clamp(HL_VMIN, HL_VMAX)
                    d_hl_tgt = hl_gauss_targets_torch(d_v_tgt)
                    d_hl_loss = -(d_hl_tgt * F.log_softmax(d_vl.float(), dim=1)).sum(dim=1).mean()
                    d_ow_loss = F.binary_cross_entropy_with_logits(d_ow_l.float(), d_z.float())
                    d_pw_tgt = 0.5 * d_z.float() + 0.5 * torch.sigmoid(d_ow_l.detach().float())
                    d_pw_loss = F.binary_cross_entropy_with_logits(d_pw_l.float(), d_pw_tgt)
                    d_loss = (d_hl_loss + 0.5 * d_ow_loss + d_pw_loss) * cfg.vf_coef * def_w
                    d_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GLOBAL_GRAD_CLIP_NORM)
                opt.step()
                with torch.no_grad():
                    cur_ps = [p.detach().float() for p in model.parameters()]
                    torch._foreach_lerp_(ema_params, cur_ps, 1.0 - cfg.ema_decay)
                for k, v in met.items():
                    m_acc[k] = m_acc.get(k, 0.0) + v
                m_cnt += 1
        opt_s = time.perf_counter() - t_opt0
        model.eval()
        copy_state_into_net_(infer_net, {k: v.detach() for k, v in model.named_parameters()})
        search_env.clear_caches()

        raw_sd = {name: p.detach().float() for name, p in model.named_parameters()}
        ema_sd = {name: ep.detach() for (name, _), ep in zip(model.named_parameters(), ema_params)}
        gen_raw_ckpt = f"{cfg.out}_gen{gen + 1}.safetensors"
        gen_ema_ckpt = f"{cfg.out}_gen{gen + 1}.ema.safetensors"
        _export_ckpt(raw_sd, gen_raw_ckpt, net_cfg, dtype=torch.float32)
        _export_ckpt(ema_sd, gen_ema_ckpt, net_cfg, dtype=torch.float32)

        avg_met = {k: v / max(1, m_cnt) for k, v in m_acc.items()}
        avg_r = float(tot_rounds) / float(tot_games) if tot_games > 0 else 0.0
        row: dict[str, Any] = {
            "type": "gen",
            "gen": gen + 1,
            "lr": cur_lr,
            "roll_s": round(roll_s, 2),
            "opt_s": round(opt_s, 2),
            "total_s": round(time.perf_counter() - t_gen0, 2),
            "games": tot_games,
            "avg_rounds": round(avg_r, 2),
            "policy_valid": tot_pv,
            "lethal_steps": tot_lethal,
            "in_grounded": in_grounded_n,
            "def_drained": def_n,
            "def_dropped_pending": def_stats["dropped_pending_steps"],
            "def_dropped_ready": def_stats["dropped_ready_steps"],
            "root_items": tot_root_items,
            "leaf_items": tot_leaf_items,
            "avg_leaf_bsz": round(tot_leaf_items / max(1, tot_leaf_calls), 1),
            **avg_met,
        }

        def _eval_variant(cand_net: EvalNet, pools: list[str], eval_seed: int) -> dict[str, Any]:
            elos: list[float] = []
            max_abs_qv = 0.0
            max_ece = 0.0
            missing_ece = False
            eval_details: list[dict[str, Any]] = []
            for pp in pools:
                res = run_cuda_arena_pool(
                    cand_net,
                    anchor_net,
                    device,
                    pp,
                    Path(pp).stem,
                    num_games=cfg.eval_games,
                    seed=eval_seed,
                    amp_dtype=amp_dtype,
                    markout_sample=cfg.markout_sample if use_cuda else min(cfg.markout_sample, 16),
                )
                elos.append(float(res.elo_delta))
                if res.ece_a is not None:
                    max_ece = max(max_ece, float(res.ece_a))
                else:
                    missing_ece = True
                if res.on_policy_q_minus_v is not None:
                    max_abs_qv = max(max_abs_qv, abs(float(res.on_policy_q_minus_v)))
                eval_details.append(asdict(res))
            return {
                "mean_elo": sum(elos) / max(1, len(elos)),
                "max_abs_qv": max_abs_qv,
                "max_ece": max_ece,
                "missing_ece": missing_ece,
                "eval_pools": eval_details,
            }

        promoted = False
        promoted_variant: str | None = None
        if cfg.eval_games > 0:
            ema_net = _build_net(net_cfg, device).eval()
            ema_net.load_state_dict(
                {k: v.to(device) for k, v in ema_sd.items()}, strict=True
            )
            pools = [_resolve_deck_spec(p.strip()) for p in cfg.eval_pools.split(",") if p.strip()]
            eval_seed = cfg.seed + gen + 1
            raw_stats = _eval_variant(model, [p for p in pools if p is not None], eval_seed)
            ema_stats = _eval_variant(ema_net, [p for p in pools if p is not None], eval_seed)
            del ema_net

            for pfx, st in (("raw", raw_stats), ("ema", ema_stats)):
                row[f"{pfx}_mean_elo"] = round(st["mean_elo"], 2)
                row[f"{pfx}_max_abs_qv"] = round(st["max_abs_qv"], 4)
                row[f"{pfx}_max_ece"] = round(st["max_ece"], 4)
                row[f"{pfx}_eval_pools"] = st["eval_pools"]

            variants = {"raw": raw_stats, "ema": ema_stats}
            winner = _select_best_passing_variant(
                variants, best_elo, cfg.max_abs_qv_gate, cfg.max_ece_gate
            )
            if winner is not None:
                win_stats = variants[winner]
                win_sd = raw_sd if winner == "raw" else ema_sd
                best_elo = win_stats["mean_elo"]
                best_gen = gen + 1
                best_variant = winner
                _export_ckpt(win_sd, f"{cfg.out}.ema.safetensors", net_cfg, dtype=torch.float32)
                _export_ckpt(win_sd, f"{cfg.out}.best.safetensors", net_cfg, dtype=torch.float32)
                promoted = True
                promoted_variant = winner
                display_name = winner
            else:
                display_name = "raw" if raw_stats["mean_elo"] >= ema_stats["mean_elo"] else "ema"

            disp = variants[display_name]
            row["mean_elo"] = round(disp["mean_elo"], 2)
            row["max_abs_qv"] = round(disp["max_abs_qv"], 4)
            row["max_ece"] = round(disp["max_ece"], 4)
            row["best_gen_variant"] = display_name
        else:
            _export_ckpt(raw_sd, f"{cfg.out}.safetensors", net_cfg, dtype=torch.float32)
            _export_ckpt(ema_sd, f"{cfg.out}.ema.safetensors", net_cfg, dtype=torch.float32)
            best_gen = gen + 1
            best_variant = "ema"
            promoted = True
            promoted_variant = "ema"

        row["promoted"] = promoted
        row["promoted_variant"] = promoted_variant
        if cfg.keep_last > 0:
            cutoff_gen = (gen + 1) - cfg.keep_last
            for old_g in range(1, cutoff_gen + 1):
                if old_g == best_gen:
                    continue
                for suffix in (".safetensors", ".ema.safetensors"):
                    old_p = Path(f"{cfg.out}_gen{old_g}{suffix}")
                    if old_p.exists():
                        old_p.unlink(missing_ok=True)
        summary_rows.append(row)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row) + "\n")
        adt_str = f" adt_ent={avg_met['adt_ent']:.3f}" if "adt_ent" in avg_met else ""
        eval_str = (
            f" | raw(elo={row['raw_mean_elo']:+.1f} qv={row['raw_max_abs_qv']:.3f} ece={row['raw_max_ece']:.3f})"
            f" ema(elo={row['ema_mean_elo']:+.1f} qv={row['ema_max_abs_qv']:.3f} ece={row['ema_max_ece']:.3f})"
            if "raw_mean_elo" in row
            else ""
        )
        print(
            f"[BlindExIt gen={gen + 1}/{cfg.gens}] roll={roll_s:.1f}s opt={opt_s:.1f}s "
            f"games={tot_games} pv={tot_pv} lethal={tot_lethal} in_g={in_grounded_n} def_d={def_n} "
            f"leaf_bsz={row['avg_leaf_bsz']} | pi={avg_met['pi_ce']:.3f} akl={avg_met['anchor_kl']:.4f} "
            f"ent={avg_met['ent']:.2f}{adt_str} v_hl={avg_met['v_hl']:.3f} v_pw={avg_met['v_pw']:.3f}"
            + eval_str
            + (f" *PROMOTED:{promoted_variant}*" if promoted else "")
        )

    return {
        "best_gen": best_gen,
        "best_elo": best_elo,
        "best_variant": best_variant,
        "gens": summary_rows,
    }


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Blind SoTree Expert Iteration for RetaimNet (v6/v8), RetaimNetV7 (v7) & RetaimNetV9 (v9)")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--out", type=str, default="../checkpoints/pt_bw_d384_l6_v8_blind_exit")
    parser.add_argument("--arch", choices=["v6", "v7", "v9"], default="v6")
    parser.add_argument("--decks", type=str, default="decks/universal_v6.toml")
    parser.add_argument("--blend-decks", type=str, default=None)
    parser.add_argument("--blend-ratio", type=float, default=0.0)
    parser.add_argument("--eval-pools", type=str, default="decks/meta.toml,decks/live_meta.toml,decks/community.toml")
    parser.add_argument("--eval-games", type=int, default=512)
    parser.add_argument("--mix-random", type=float, default=0.05)
    parser.add_argument("--mutate-ratio", type=float, default=0.15)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=128)
    parser.add_argument("--num-worlds", type=int, default=8)
    parser.add_argument("--sims-per-world", type=int, default=32)
    parser.add_argument("--max-considered-actions", type=int, default=8)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--c-scale", type=float, default=5.0)
    parser.add_argument("--max-lethal-depth", type=int, default=5)
    parser.add_argument("--anchor-opp-ratio", type=float, default=0.50)
    parser.add_argument("--num-workers", type=int, default=64)
    parser.add_argument("--sample-temp", type=float, default=1.0)
    parser.add_argument("--gens", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.25)
    parser.add_argument("--warmup-gens", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--alpha-mc", type=float, default=1.0)
    parser.add_argument("--beta-anchor", type=float, default=0.20)
    parser.add_argument("--ent-coef", type=float, default=0.004)
    parser.add_argument("--vf-coef", type=float, default=0.18)
    parser.add_argument("--belief-coef", type=float, default=0.25)
    parser.add_argument("--ema-decay", type=float, default=0.90)
    parser.add_argument("--max-abs-qv-gate", type=float, default=0.035)
    parser.add_argument("--max-ece-gate", type=float, default=0.035)
    parser.add_argument("--markout-sample", type=int, default=1024)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--compile", dest="compile_mode", choices=["none", "default"], default="default")
    parser.add_argument("--precision", choices=["bf16", "f16", "f32"], default="bf16")
    parser.add_argument("--attn", dest="attn_backend", choices=["hybrid", "efficient", "sdpa", "flex", "math"], default="hybrid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_blind_exit(BlindExitConfig(**vars(args)))


if __name__ == "__main__":
    main()
