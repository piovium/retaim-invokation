# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""SOTA Blackwell PyTorch RL trainer for Retaim Invokation (`v6`/`v7`/`v9` Core-32 + Context-64).

Architecture:
- Zero-copy GIL-free PyO3 `PyBatchEnv` writing directly into double-buffered pinned host tensors.
- Dedicated CUDA H2D copy stream overlapped with Rayon CPU stepping on 48 Zen 5 vCPUs.
- Exact battle-tested Rust `compute_gae_eor_hl_targets_ptrs` (alternating zero-sum GAE, z_targets,
  KataGo EOR backward scan, EMA advantage scaling, HL-Gauss 31-bin CDF targets).
- Separate `torch.compile` regions (`rollout_step`, `rnad_chunk`, `ppo_mb_step`) with static
  shadow networks (`infer_net`, `reg_net`, `active_opp_net`) updated strictly in-place so CUDA
  Graphs stay warm forever.
- Native PyTorch 2.9+ split `SlicedSOAP` / `Muon` + `AdamW(fused=True)`, optional `torchao` FP8
  for `d >= 512`.
- Atomic `.safetensors` + `.ema.safetensors` export directly loadable by pure-Rust `retaim-ai`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from . import _retaim_native as native
from .cuda_arena import load_eval_net, measure_on_policy_1ply_markout
from .deferred_mc import DeferredMcBuffer, GpuDeferredMcBuffer
from .eval import (
    evaluate_focus_vs_pool,
    evaluate_generalization_suite,
    evaluate_pool,
    evaluate_pool_detailed,
)
from .gts_ir_net import GtsIrNet, load_gts_encoder_sidecar
from .health_gate import (
    HealthGateConfig,
    HealthGateState,
    RedoDeadFfnMonitor,
    check_trunk_rms_ratio,
    preflight_ratio_probe,
)
from .model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    OPP_HAND_SLOTS,
    PRIVILEGED_DIM,
    RetaimNet,
    RetaimNetConfig,
    export_safetensors,
    load_and_verify_safetensors,
    verify_attention_backward,
)
from .model_v7 import (
    ARCH_V7_NAME,
    HJI_CBF_DIM,
    RetaimNetV7,
    RetaimNetV7Config,
    adt_mode_entropy,
    expectile_loss,
    export_safetensors_v7,
    load_and_verify_safetensors_v7,
)
from .model_v9 import (
    _TRAIN_ONLY_EXPORT_PREFIXES,
    ARCH_V9_NAME,
    MY_DECK_SLOTS,
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
    invert_radial_soft_cap,
    load_and_verify_safetensors_v9,
    radial_soft_cap,
)
from .model_v12 import (
    ARCH_V12_NAME,
    V12_ACTOR_OBS_DIM,
    V12_MY_PILE_BAG_SLOTS,
    V12_NUM_ENTITY_TOKENS,
    V12_OPP_PLAYED_BAG_SLOTS,
    V12_PRIVILEGED_DIM,
    RetaimNetV12,
    RetaimNetV12Config,
    export_safetensors_v12,
    load_and_verify_safetensors_v12,
)

AnyNet = RetaimNet | RetaimNetV7 | RetaimNetV9 | RetaimNetV12
AnyNetCfg = RetaimNetConfig | RetaimNetV7Config | RetaimNetV9Config | RetaimNetV12Config
from .pfsp import (
    StratifiedPfspPool,
    copy_state_into_net_,
    write_json_atomic,
)
from .saddle_solver import (
    AndersonAccelerator,
    PastExtragradientHelper,
    imex_rnad_forward_kl_loss,
)
from .sliced_muon import (
    SlicedMuon,
    build_sliced_muon_param_groups,
    classify_param_for_muon,
    sliced_muon_coverage,
)
from .sliced_soap import SlicedSOAP
from .spot_ops import (
    SpotPreemptionWatcher,
    load_optimizer_safetensors,
    save_optimizer_safetensors,
)
from .v12_probes import (
    MultiSlotPfspManager,
    V12ProbeConfig,
    select_card_entropy_floor_loss,
)

PPO_TARGET_KL = 0.025
GLOBAL_GRAD_CLIP_NORM = 0.5
_REPO_ROOT = Path(__file__).resolve().parents[2]


_DECK_ALIASES: dict[str, str] = {
    "v7.3": "decks/meta.toml",
    "latest": "decks/meta.toml",
    "meta": "decks/meta.toml",
    "classic": "decks/classic.toml",
    "v6": "decks/v6_curriculum.toml",
    "v6-curriculum": "decks/v6_curriculum.toml",
    "universal": "decks/universal.toml",
    "universal_v6": "decks/universal_v6.toml",
}


def _resolve_deck_spec(spec: str | None) -> str | None:
    if spec is None or spec in ("v7.3", "latest", "classic", "meta", "v6", "v6-curriculum", "universal_v6"):
        return spec
    if Path(spec).exists():
        return spec
    cand = _REPO_ROOT / spec
    return str(cand) if cand.exists() else spec


def _resolve_deck_toml_path(spec: str | None) -> Path:
    effective = "v7.3" if spec is None else spec
    if effective in _DECK_ALIASES:
        cand = _REPO_ROOT / _DECK_ALIASES[effective]
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Deck alias `{effective}` resolved to missing file: {cand}")
    p = Path(effective)
    if p.exists():
        return p
    cand = _REPO_ROOT / effective
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Deck TOML not found: {effective}")


def _escape_toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _build_blended_deck_toml(
    primary_spec: str | None,
    blend_spec: str,
    blend_ratio: float,
    cache_dir: Path | None = None,
) -> str:
    """Merge two TOML deck pools into a deterministic weight-scaled TOML file.

    The primary pool receives `(1 - blend_ratio)` of total mass (10000.0) and the blend pool
    receives `blend_ratio`. Duplicate exact `share_code` entries sum their scaled weights and
    union tags so sampling probabilities match the exact convex mixture.
    """
    if not (0.0 <= blend_ratio <= 1.0):
        raise ValueError(f"--blend-ratio must be in [0.0, 1.0], got {blend_ratio}")
    if blend_ratio == 0.0:
        resolved = _resolve_deck_spec(primary_spec)
        return "v7.3" if resolved is None else resolved
    if blend_ratio == 1.0:
        resolved = _resolve_deck_spec(blend_spec)
        assert resolved is not None
        return resolved

    p_path = _resolve_deck_toml_path(primary_spec)
    b_path = _resolve_deck_toml_path(blend_spec)
    p_raw = p_path.read_bytes()
    b_raw = b_path.read_bytes()
    p_decks = tomllib.loads(p_raw.decode("utf-8")).get("deck", [])
    b_decks = tomllib.loads(b_raw.decode("utf-8")).get("deck", [])
    if not p_decks:
        raise ValueError(f"Primary deck pool has no [[deck]] entries: {p_path}")
    if not b_decks:
        raise ValueError(f"Blend deck pool has no [[deck]] entries: {b_path}")

    p_sum = sum(max(0.0, float(d.get("weight", 1.0))) for d in p_decks)
    b_sum = sum(max(0.0, float(d.get("weight", 1.0))) for d in b_decks)
    if p_sum <= 0.0:
        raise ValueError(f"Primary deck pool has non-positive total weight: {p_path}")
    if b_sum <= 0.0:
        raise ValueError(f"Blend deck pool has non-positive total weight: {b_path}")

    target_total = 10000.0
    p_scale = target_total * (1.0 - blend_ratio) / p_sum
    b_scale = target_total * blend_ratio / b_sum

    digest_h = hashlib.sha256()
    digest_h.update(f"ratio={blend_ratio:.8f}\n".encode())
    digest_h.update(b"primary:\n")
    digest_h.update(p_raw)
    digest_h.update(b"\nblend:\n")
    digest_h.update(b_raw)
    digest = digest_h.hexdigest()[:16]

    out_dir = cache_dir if cache_dir is not None else (_REPO_ROOT / "runs" / "blended_decks")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        out_dir = Path(tempfile.gettempdir()) / "retaim_blended_decks"
        out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"blend_{digest}.toml"
    if out_path.exists():
        return str(out_path)

    merged: dict[str, dict[str, Any]] = {}
    for decks, scale in ((p_decks, p_scale), (b_decks, b_scale)):
        for d in decks:
            code = str(d["share_code"])
            w = max(0.0, float(d.get("weight", 1.0))) * scale
            if w <= 0.0:
                continue
            tags = [str(t) for t in d.get("tags", [])]
            if code in merged:
                merged[code]["weight"] += w
                existing_tags = merged[code]["tags"]
                for t in tags:
                    if t not in existing_tags:
                        existing_tags.append(t)
            else:
                merged[code] = {
                    "name": str(d.get("name", "deck")),
                    "share_code": code,
                    "weight": w,
                    "tags": tags,
                }

    lines = [
        "# Auto-generated blended deck pool (deterministic weight-scaled convex mixture)\n",
        f"# primary={p_path.name} ({(1.0 - blend_ratio) * 100:.2f}%) | blend={b_path.name} ({blend_ratio * 100:.2f}%)\n",
        f"# unique_decks={len(merged)} | target_total_weight={target_total:.1f}\n\n",
    ]
    for rec in merged.values():
        tags_str = ", ".join(_escape_toml_str(t) for t in rec["tags"])
        lines.append(
            "[[deck]]\n"
            f"name = {_escape_toml_str(rec['name'])}\n"
            f"share_code = {_escape_toml_str(rec['share_code'])}\n"
            f"weight = {rec['weight']:.6f}\n"
            f"tags = [{tags_str}]\n\n"
        )

    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_dir,
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_name = tmp_f.name
            tmp_f.write("".join(lines))
        os.replace(tmp_name, out_path)
    except BaseException:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return str(out_path)


def _get_git_sha() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _summarize_deck_pool_contract(decks_spec: str | None) -> dict[str, Any] | None:
    """Compute effective sample size, clamping count, and meta-20 mass share for a TOML pool."""
    try:
        pool_path = _resolve_deck_toml_path(decks_spec)
        decks = tomllib.loads(pool_path.read_text(encoding="utf-8")).get("deck", [])
    except (FileNotFoundError, OSError, tomllib.TOMLDecodeError):
        return None
    if not decks:
        return None

    raw_weights: list[float] = []
    eff_weights: list[float] = []
    codes: list[str] = []
    clamped = 0
    for d in decks:
        raw_w = float(d.get("weight", 1.0))
        if math.isfinite(raw_w) and raw_w < 0.01:
            clamped += 1
        eff_w = max(0.01, raw_w) if math.isfinite(raw_w) else 1.0
        raw_weights.append(raw_w)
        eff_weights.append(eff_w)
        codes.append(str(d.get("share_code", "")))

    w_sum = sum(eff_weights)
    w_sq_sum = sum(w * w for w in eff_weights)
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 0.0
    n_decks = len(eff_weights)

    meta20_share_pct = 0.0
    meta_path = _REPO_ROOT / "decks" / "meta.toml"
    if meta_path.exists() and w_sum > 0.0:
        try:
            meta_decks = tomllib.loads(meta_path.read_text(encoding="utf-8")).get("deck", [])
            meta_codes = {str(d.get("share_code", "")) for d in meta_decks if d.get("share_code")}
            meta_mass = sum(w for c, w in zip(codes, eff_weights) if c in meta_codes)
            meta20_share_pct = 100.0 * meta_mass / w_sum
        except (OSError, tomllib.TOMLDecodeError):
            pass

    return {
        "path": str(pool_path),
        "n": n_decks,
        "ess": ess,
        "ess_pct": (100.0 * ess / n_decks) if n_decks > 0 else 0.0,
        "w_min": min(eff_weights),
        "w_max": max(eff_weights),
        "clamped": clamped,
        "meta20_share_pct": meta20_share_pct,
    }


def _same_deck_pool(a: str | None, b: str | None) -> bool:
    if a == b:
        return True
    if a in (None, "v7.3", "latest") and b in (None, "v7.3", "latest"):
        return True
    if a is not None and b is not None and Path(a).exists() and Path(b).exists():
        return Path(a).resolve() == Path(b).resolve()
    return False
HP_SHAPING_DECAY_STEPS = 25_000_000
Z_LOSS_COEF = 1e-4
AUX_EOR_HP_COEF = 0.10
AUX_EOR_SURV_COEF = 0.05
AUX_EOR_KO_COEF = 0.05
V7_BELIEF_STATIC_COEF = 0.15
V7_V_JUMP_COEF = 0.10
V7_HJI_CBF_COEF = 0.10
V7_HJI_CBF_TAU = 0.15
V7_ADT_ENT_COEF = 0.005
V9_IAAC_WIN_COEF = 0.25
V9_BELIEF_STATIC_COEF = 0.08
V9_ADT_ENT_COEF = 0.005
V9_PPO_EOR_SCALE = 0.60  # 0.60 * 0.20 = 0.12 in PPO; PPG keeps full 0.20
PHASE_ACTION = 3

PRESETS: tuple[str, ...] = (
    "cpu",
    "l4",
    "blackwell",
    "blackwell-384",
    "blackwell-384-l6",
    "blackwell-512",
    "blackwell-v6-prep",
    "blackwell-v6",
    "blackwell-v7",
    "blackwell-v8",
    "blackwell-v8-unified",
    "blackwell-v9-fast",
    "blackwell-v9-base",
    "blackwell-v9-deep",
    "blackwell-v11-deep",
    "blackwell-v10-p1-fast",
    "blackwell-v10-p3-fast",
    "blackwell-v10-fast",
    "blackwell-v10-base",
    "blackwell-v10-deep",
)


def compute_hp_shaping_scale(
    global_steps: int,
    *,
    is_resume: bool = False,
    continuous_on_resume: bool = False,
    start_update: int = 0,
    fallback_steps_per_update: int = 0,
) -> float:
    """Linearly decay potential-based `hp_shaping` from 1.0 -> 0.0 over `HP_SHAPING_DECAY_STEPS`."""
    if is_resume and not continuous_on_resume:
        return 0.0
    eff_steps = (
        global_steps
        if (global_steps > 0 or start_update == 0)
        else (start_update * fallback_steps_per_update)
    )
    if eff_steps >= HP_SHAPING_DECAY_STEPS:
        return 0.0
    return max(0.0, min(1.0, 1.0 - eff_steps / HP_SHAPING_DECAY_STEPS))


def _compute_effective_ema_decay(
    ema_decay: float,
    update: int,
    upd: int,
    total_updates: int,
    lr_schedule: str,
    warmup_updates: int = 0,
) -> float:
    """Compute EMA decay with end-of-WSD taper toward `min(ema_decay, 0.80)` to eliminate cooldown lag."""
    target = float(ema_decay)
    if lr_schedule == "wsd" and target > 0.80:
        prog = compute_schedule_progress(upd, total_updates, lr_schedule, warmup_updates=warmup_updates)
        if prog > 0.0:
            target = target + (0.80 - target) * prog
    return min(target, float(update + 1) / float(update + 10))


def compute_schedule_progress(
    update_idx: int,
    total_updates: int,
    schedule: str = "cosine",
    warmup_updates: int = 0,
) -> float:
    """Return decay progress in `[0.0, 1.0]` for 0-based `update_idx`.

    - `"cosine"`: `idx / total` over the whole run.
    - `"wsd"`: stays at `0.0` during the plateau (`idx < decay_start`), then ramps
      smoothly `0.0 -> 1.0` across the final 15% decay phase.
    """
    total = max(1, total_updates)
    idx = max(0, min(update_idx, total - 1))
    if schedule == "cosine":
        return idx / total
    if schedule == "wsd":
        decay_steps = max(1, round(total * 0.15))
        decay_start = max(warmup_updates, total - decay_steps)
        if idx < decay_start:
            return 0.0
        if total - 1 <= decay_start:
            return 1.0
        return max(0.0, min(1.0, (idx - decay_start) / (total - 1 - decay_start)))
    raise ValueError(f"Unknown lr schedule: {schedule}")


def compute_ent_coef(
    update_idx: int,
    total_updates: int,
    ent_start: float,
    ent_end: float,
    schedule: str = "cosine",
    warmup_updates: int = 0,
) -> float:
    """Compute per-update entropy coefficient synchronized with the active schedule."""
    progress = compute_schedule_progress(update_idx, total_updates, schedule, warmup_updates=warmup_updates)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(ent_end + (ent_start - ent_end) * cosine)


def compute_lr(
    update_idx: int,
    total_updates: int,
    peak_lr: float,
    warmup_updates: int,
    min_lr_frac: float = 0.10,
    schedule: str = "cosine",
) -> float:
    """Compute per-update learning rate for 0-based `update_idx` in `[0, total_updates)`.

    Supported schedules:
    - `"cosine"`: linear warmup -> cosine decay to `peak_lr * min_lr_frac`.
    - `"wsd"`: linear warmup -> flat plateau at `peak_lr` -> cosine decay over final 15%.
    """
    total = max(1, total_updates)
    idx = max(0, min(update_idx, total - 1))
    step = idx + 1
    if warmup_updates > 0 and step <= warmup_updates:
        return float(peak_lr * (step / warmup_updates))
    progress = compute_schedule_progress(idx, total, schedule, warmup_updates=warmup_updates)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(peak_lr * (min_lr_frac + (1.0 - min_lr_frac) * cosine))


def compute_rnad_eta(
    update_idx: int,
    total_updates: int,
    eta_start: float,
    eta_end: float | None,
    ent_start: float,
    ent_end: float,
    schedule: str = "cosine",
    warmup_updates: int = 0,
) -> float:
    """Compute R-NaD regularization eta, optionally co-decaying with the entropy schedule."""
    if eta_end is None:
        return float(eta_start)
    progress = compute_schedule_progress(update_idx, total_updates, schedule, warmup_updates=warmup_updates)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    ent_cur = ent_end + (ent_start - ent_end) * cosine
    ent_span = ent_start - ent_end
    if abs(ent_span) > 1e-12:
        frac = max(0.0, min(1.0, (ent_cur - ent_end) / ent_span))
    else:
        frac = cosine
    return float(eta_end + (eta_start - eta_end) * frac)


@dataclass
class TrainConfig:
    preset: str = "blackwell"
    arch: str = "v6"  # "v6" | "v7" | "v9"
    num_envs: int = 4096
    rollout_steps: int = 64
    total_updates: int = 100
    minibatch_size: int = 16384
    grad_accum: int = 1
    ppo_epochs: int = 2
    ppg_every: int = 0
    ppg_beta_kl: float = 1.0
    lr: float = 3e-4
    lr_schedule: str = "cosine"  # "cosine" | "wsd"
    gamma: float = 0.999
    gae_lambda: float = 0.95
    mg_gae: bool = False
    mg_lambda_coarse: float = 0.99
    mg_lambda_fine: float = 0.92
    clip_coef: float = 0.2
    ent_coef: float = 0.015
    ent_coef_end: float | None = None
    vf_coef: float = 0.18
    belief_coef: float = 0.25
    rnad_eta: float = 0.02
    rnad_eta_end: float | None = None
    rnad_sync_every: int = 50
    reg_ema_tau: float = 0.0
    imex_rnad: bool = False
    imex_h_eff: float = 0.25
    peg_beta: float = 0.0
    aa_window: int = 0
    sp_only_value_loss: bool = False
    pwin_z_weight: float = 0.50
    use_critic_opp_hand: bool = False
    deferred_mc_value: bool = False
    gpu_deferred_mc: bool | None = None  # None = auto (ON on CUDA when num_envs <= 2048)
    def_mc_max_pending: int = 256
    frozen_opp_path: str | None = None
    frozen_opp_ratio: float = 1.0
    hp_shaping: float = 0.015
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    use_relu_sq: bool = True
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    id_dropout: float = 0.0
    attn_backend: str = "efficient"
    compile_mode: str = "default"  # "none" | "default" | "reduce-overhead" | "max-autotune-no-cudagraphs"
    precision: str = "bf16"  # "bf16" | "f16" | "f32"
    optimizer: str = "adamw"  # "adamw" | "muon" | "sliced-muon" | "sliced-soap"
    muon_momentum: float = 0.95
    soap_freq: int = 10
    max_precond_dim: int = 0  # 0 = cfg.d_model
    weight_decay: float = 1e-4
    warmup_updates: int = 25
    muon_include_qkv: bool = False
    simba_proj: bool = False
    fp8: bool = False
    fp8_recipe: str = "rowwise"
    ema_decay: float = 0.995
    exploiter_ratio: float = 0.20
    pfsp_pool_size: int = 24
    pfsp_snapshot_every: int = 35
    pfsp_switch_every: int = 4
    log_every: int = 5
    eval_every: int = 20
    eval_games: int = 32
    save_every: int = 20
    save_path: str = "checkpoints/pt_latest"
    resume_path: str | None = None
    init_from_path: str | None = None
    keep_pfsp_from: str | None = None
    allow_resume_override: bool = False
    explicit_weight_decay: bool = False
    explicit_id_emb_wd: bool = False
    explicit_muon_momentum: bool = False
    explicit_hp_shaping: bool = False
    decks_path: str | None = None
    blend_decks_path: str | None = None
    blend_ratio: float = 0.0
    focus_decks_path: str | None = None
    focus_ratio: float = 0.85
    mix_random: float = 0.30
    mutate_ratio: float = 0.15
    target_updates: int | None = None
    stop_at_update: int | None = None
    champ_ckpt_path: str | None = None
    champ_eval_every: int = 0
    champ_eval_games: int = 512
    # v9 GTS-Core architecture, curriculum, and aux controls
    use_gts_ir_net: bool = True
    use_block_attnres: bool = True
    attnres_groups: int = 4
    use_full_bus96: bool = True
    use_r0_deck_compiler: bool = True
    use_adt_modes: bool = True
    use_sheaf_equip: bool = True
    use_simple_deck_pool: bool = False
    use_isotropic_96: bool = False
    use_peri_ln: bool = False
    deck_dropout: float = 0.10
    id_soft_cap_radius: float = 1.5
    id_emb_wd: float = 0.08
    gts_encoder_lr_scale: float = 0.5
    gts_encoder_grad_clip: float = 0.25
    ppg_id_dropout: float = 0.25
    ppg_char_id_dropout: float = 0.15
    ppg_ir_slot_dropout: float = 0.10
    v9_curriculum: bool = False
    v9_slice_probs: tuple[float, float, float, float] = (0.25, 0.20, 0.40, 0.15)
    v9_sharp_mirror_prob: float = 0.0
    sharp_decks_path: str | None = None
    lethal_mine_cap: int = 0
    lethal_mine_coef: float = 0.04
    nrs_aux_coef: float = 0.125
    r0_aux_coef: float = 0.10
    gts_ir_aux_coef: float = 0.05
    # v10 Batch B trainer/RL controls (all default False for v9 backwards compatibility)
    use_iaac_pwin_teacher: bool = False
    r0_balance_seats: bool = False
    ppg_deferred_anchor: bool = False
    preserve_bc_on_kl_stop: bool = False
    stratify_adv_by_sp: bool = False
    resume_continuous_hp_shaping: bool = False
    mask_adt_entropy: bool = False
    pfsp_fp32_snapshots: bool = False
    schema_version: int = 9
    use_v10_bus_tables: bool = False
    # Python-only v12 Probe 12.3 controls (`use_factored_mulligan=False` isolates v12 schema cleanly)
    use_full_bus128: bool = True
    use_factored_mulligan: bool = False
    static_sem_v12_path: str | None = None
    gts_bus_v12_path: str | None = None
    # Wave-2 v12 exploration probe controls (defaults reproduce baseline bit-for-bit)
    active_pfsp_opps: int = 1
    select_ent_floor: float = 0.0
    select_ent_target_ratio: float = 0.0
    deck_temp_alpha: float = 1.0
    min_char_card_floor: bool = False
    cross_slice_sharp_prob: float = 0.0
    seed: int = 42
    profile: bool = False


def parse_v9_slice_probs(raw: str) -> tuple[float, float, float, float]:
    """Parse comma-separated 4-slice probabilities into a validated 4-tuple."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4 or any(not p for p in parts):
        raise ValueError(f"--v9-slice-probs expects 4 non-empty comma-separated floats, got {raw!r}")
    vals = tuple(float(p) for p in parts)
    if not all(math.isfinite(x) and x >= 0.0 for x in vals) or sum(vals) <= 0.0:
        raise ValueError(
            f"--v9-slice-probs values must be finite, non-negative, and sum > 0, got {vals!r}"
        )
    return (vals[0], vals[1], vals[2], vals[3])


def _estimate_gpu_deferred_mc_bytes(cfg: TrainConfig) -> int:
    """Estimate peak GPU bytes for `GpuDeferredMcBuffer` (`pending + ready + drain clone`)."""
    n = cfg.num_envs
    t_steps = cfg.rollout_steps
    p = cfg.def_mc_max_pending
    r = max(262_144, t_steps * n)
    drain = min(r, t_steps * n)
    obs_item = 4 if cfg.precision == "f32" else 2
    obs_dim = V12_ACTOR_OBS_DIM if cfg.schema_version == 12 else ACTOR_OBS_DIM
    tok_dim = V12_NUM_ENTITY_TOKENS if cfg.schema_version == 12 else NUM_ENTITY_TOKENS
    priv_dim = (
        V12_PRIVILEGED_DIM
        if cfg.schema_version == 12
        else (int(native.V10_PRIVILEGED_DIM) if cfg.schema_version == 10 else PRIVILEGED_DIM)
    )
    bag_bytes = (
        (V12_MY_PILE_BAG_SLOTS + V12_OPP_PLAYED_BAG_SLOTS) * 4 if cfg.schema_version == 12 else 0
    )
    base_bytes = (
        obs_dim * obs_item
        + priv_dim * obs_item
        + tok_dim * 4
        + CHAR_EQUIP_SLOTS * 4
        + (MY_DECK_SLOTS * 4 if cfg.arch == "v9" else 0)
        + bag_bytes
        + (OPP_HAND_SLOTS * 4 if cfg.use_critic_opp_hand else 0)
        + (ACTION_SPACE_SIZE if cfg.ppg_deferred_anchor else 0)
    )
    return n * p * (base_bytes + 1) + (r + drain) * (base_bytes + 4)


def validate_train_cfg(cfg: TrainConfig) -> None:
    """Fail-fast validation of training configuration invariants."""
    if cfg.arch not in ("v6", "v7", "v9", "v12"):
        raise ValueError(f"--arch must be 'v6', 'v7', 'v9', or 'v12', got {cfg.arch!r}")
    if cfg.schema_version not in (9, 10, 12):
        raise ValueError(f"--schema-version must be 9, 10, or 12, got {cfg.schema_version}")
    if cfg.arch == "v12":
        if cfg.schema_version != 12:
            raise ValueError(f"--arch v12 requires --schema-version=12, got {cfg.schema_version}")
        if cfg.lethal_mine_cap > 0:
            raise ValueError("--lethal-mine-cap is not yet supported for --arch v12")
        if cfg.use_factored_mulligan:
            raise ValueError(
                "--factored-mulligan (#14) is integrated & tested in model_v12.py, "
                "not yet wired into train.py's 122-action PPO loop; keep --no-factored-mulligan for Probe 12.3"
            )
    elif cfg.schema_version == 12:
        raise ValueError("--schema-version=12 requires --arch v12")
    elif cfg.schema_version != 9 and cfg.arch != "v9":
        raise ValueError(f"--schema-version={cfg.schema_version} requires --arch v9")
    if cfg.use_v10_bus_tables and cfg.arch != "v9":
        raise ValueError("--v10-bus-tables requires --arch v9")
    if cfg.use_r0_deck_compiler and cfg.use_simple_deck_pool:
        raise ValueError("--r0-deck-compiler and --simple-deck-pool are mutually exclusive")
    if cfg.resume_path is not None and cfg.init_from_path is not None:
        raise ValueError("--resume and --init-from are mutually exclusive")
    if cfg.keep_pfsp_from is not None and cfg.init_from_path is None:
        raise ValueError("--keep-pfsp-from requires --init-from")
    if cfg.frozen_opp_path is not None and not (0.0 < cfg.frozen_opp_ratio <= 1.0):
        raise ValueError(
            f"--frozen-opp-ratio must be in (0.0, 1.0], got {cfg.frozen_opp_ratio}"
        )
    if cfg.blend_decks_path is not None:
        if not (0.0 < cfg.blend_ratio < 1.0):
            raise ValueError(
                f"--blend-decks requires --blend-ratio strictly in (0.0, 1.0), got {cfg.blend_ratio}"
            )
    elif cfg.blend_ratio != 0.0:
        raise ValueError(
            f"--blend-ratio={cfg.blend_ratio} requires --blend-decks to be set"
        )
    for name, val in (
        ("focus_ratio", cfg.focus_ratio),
        ("mix_random", cfg.mix_random),
        ("mutate_ratio", cfg.mutate_ratio),
        ("exploiter_ratio", cfg.exploiter_ratio),
        ("ema_decay", cfg.ema_decay),
        ("reg_ema_tau", cfg.reg_ema_tau),
        ("pwin_z_weight", cfg.pwin_z_weight),
        ("gae_lambda", cfg.gae_lambda),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")
    if not (0.0 <= cfg.id_dropout < 1.0):
        raise ValueError(f"id_dropout must be in [0.0, 1.0), got {cfg.id_dropout}")
    for name, val in (
        ("deck_dropout", cfg.deck_dropout),
        ("ppg_id_dropout", cfg.ppg_id_dropout),
        ("ppg_char_id_dropout", cfg.ppg_char_id_dropout),
        ("ppg_ir_slot_dropout", cfg.ppg_ir_slot_dropout),
    ):
        if not (0.0 <= val < 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0), got {val}")
    if cfg.lethal_mine_cap < 0:
        raise ValueError(f"lethal_mine_cap must be >= 0, got {cfg.lethal_mine_cap}")
    if cfg.max_precond_dim < 0:
        raise ValueError(f"max_precond_dim must be >= 0, got {cfg.max_precond_dim}")
    if cfg.def_mc_max_pending < 1:
        raise ValueError(f"def_mc_max_pending must be >= 1, got {cfg.def_mc_max_pending}")
    if cfg.gpu_deferred_mc is True:
        if cfg.num_envs >= 4096 and cfg.minibatch_size >= 32768:
            raise ValueError(
                f"gpu_deferred_mc=True with num_envs={cfg.num_envs} >= 4096 and "
                f"minibatch_size={cfg.minibatch_size} >= 32768 exceeds 96 GiB Blackwell VRAM; "
                "pass --no-gpu-deferred-mc or reduce --num-envs / --minibatch."
            )
        est_bytes = _estimate_gpu_deferred_mc_bytes(cfg)
        limit_bytes = 10 * 1024**3
        if est_bytes > limit_bytes:
            raise ValueError(
                f"gpu_deferred_mc=True estimated peak {est_bytes / (1024**3):.2f} GiB > "
                f"{limit_bytes / (1024**3):.1f} GiB limit "
                f"(num_envs={cfg.num_envs}, rollout_steps={cfg.rollout_steps}, "
                f"def_mc_max_pending={cfg.def_mc_max_pending}, precision={cfg.precision}); "
                "pass --no-gpu-deferred-mc or reduce --def-mc-max-pending / --num-envs."
            )
    V12ProbeConfig(
        active_opps=cfg.active_pfsp_opps,
        select_ent_floor=cfg.select_ent_floor,
        select_ent_target_ratio=cfg.select_ent_target_ratio,
        deck_temp_alpha=cfg.deck_temp_alpha,
        min_char_card_floor=cfg.min_char_card_floor,
        cross_slice_sharp_prob=cfg.cross_slice_sharp_prob,
    ).validate()
    if (
        len(cfg.v9_slice_probs) != 4
        or not all(math.isfinite(x) and x >= 0.0 for x in cfg.v9_slice_probs)
        or sum(cfg.v9_slice_probs) <= 0.0
    ):
        raise ValueError(
            f"v9_slice_probs must contain 4 finite non-negative floats summing > 0, got {cfg.v9_slice_probs!r}"
        )
    if not math.isfinite(cfg.v9_sharp_mirror_prob) or not (0.0 <= cfg.v9_sharp_mirror_prob <= 1.0):
        raise ValueError(
            f"v9_sharp_mirror_prob must be finite and in [0.0, 1.0], got {cfg.v9_sharp_mirror_prob}"
        )
    if not (0.0 < cfg.gamma <= 1.0):
        raise ValueError(f"gamma must be in (0.0, 1.0], got {cfg.gamma}")
    if cfg.ffn_mult < 1:
        raise ValueError(f"ffn_mult must be >= 1, got {cfg.ffn_mult}")
    if cfg.d_model <= 0 or cfg.n_heads <= 0 or cfg.d_model % cfg.n_heads != 0:
        raise ValueError(
            f"d_model ({cfg.d_model}) must be positive and divisible by n_heads ({cfg.n_heads})"
        )
    if cfg.num_envs <= 0 or cfg.rollout_steps <= 0 or cfg.minibatch_size <= 0:
        raise ValueError(
            f"num_envs ({cfg.num_envs}), rollout_steps ({cfg.rollout_steps}), and "
            f"minibatch_size ({cfg.minibatch_size}) must be positive"
        )
    if cfg.grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {cfg.grad_accum}")
    if cfg.total_updates < 1:
        raise ValueError(f"total_updates must be >= 1, got {cfg.total_updates}")
    if cfg.target_updates is not None and cfg.target_updates < 1:
        raise ValueError(f"target_updates must be >= 1, got {cfg.target_updates}")
    if cfg.stop_at_update is not None and cfg.stop_at_update < 1:
        raise ValueError(f"stop_at_update must be >= 1, got {cfg.stop_at_update}")
    if cfg.champ_eval_every < 0:
        raise ValueError(f"champ_eval_every must be >= 0, got {cfg.champ_eval_every}")
    if cfg.champ_eval_games < 2:
        raise ValueError(f"champ_eval_games must be >= 2, got {cfg.champ_eval_games}")
    if cfg.resume_path is not None and cfg.target_updates is None:
        raise ValueError(
            "--resume requires explicit --target-updates (prevents silent WSD schedule stretch on preemption)"
        )
    if cfg.champ_ckpt_path is not None:
        if not Path(cfg.champ_ckpt_path).exists():
            raise ValueError(f"--champ-ckpt not found: {cfg.champ_ckpt_path}")
        if cfg.champ_eval_every == 0:
            raise ValueError("--champ-ckpt requires --champ-eval-every > 0")
    elif cfg.champ_eval_every > 0:
        raise ValueError("--champ-eval-every > 0 requires --champ-ckpt")
    if cfg.simba_proj:
        raise ValueError(
            "--simba-proj was removed (rejected trap in docs/ROADMAP_ARCHIVE.md §7 / docs/EMPIRICAL_LEDGER.md)"
        )
    batch_total = cfg.num_envs * cfg.rollout_steps
    if batch_total % cfg.minibatch_size != 0:
        raise ValueError(
            f"(num_envs * rollout_steps) = {batch_total} must be divisible by minibatch_size ({cfg.minibatch_size})"
        )


def resolve_resume_seed(base_seed: int, start_update: int) -> int:
    """Derive a deterministic non-overlapping seed when resuming from `start_update > 0`."""
    if start_update <= 0:
        return int(base_seed) & 0x7FFF_FFFF
    return (int(base_seed) + int(start_update) * 1_000_003) & 0x7FFF_FFFF


def apply_init_from_defaults(cfg: TrainConfig) -> bool:
    """Force `hp_shaping = 0.0` on `--init-from` unless explicitly passed on CLI."""
    if cfg.init_from_path is not None and not cfg.explicit_hp_shaping and cfg.hp_shaping != 0.0:
        cfg.hp_shaping = 0.0
        return True
    return False


def preset_config(preset: str) -> TrainConfig:
    if preset == "cpu":
        return TrainConfig(
            preset="cpu",
            num_envs=32,
            rollout_steps=32,
            total_updates=10,
            minibatch_size=256,
            d_model=64,
            n_heads=4,
            n_layers=2,
            compile_mode="none",
            precision="f32",
            save_path="checkpoints/pt_cpu_smoke",
        )
    if preset == "l4":
        return TrainConfig(
            preset="l4",
            num_envs=2048,
            rollout_steps=128,
            total_updates=1000,
            minibatch_size=8192,
            d_model=256,
            n_heads=8,
            n_layers=4,
            save_path="checkpoints/pt_l4_v50",
        )
    if preset == "blackwell":
        return TrainConfig(
            preset="blackwell",
            num_envs=4096,
            rollout_steps=64,
            total_updates=2000,
            minibatch_size=16384,
            d_model=256,
            n_heads=8,
            n_layers=4,
            save_path="checkpoints/pt_bw_d256_v50",
        )
    if preset == "blackwell-384":
        return TrainConfig(
            preset="blackwell-384",
            num_envs=4096,
            rollout_steps=64,
            total_updates=2000,
            minibatch_size=16384,
            d_model=384,
            n_heads=6,
            n_layers=4,
            save_path="checkpoints/pt_bw_d384_v50",
        )
    if preset == "blackwell-384-l6":
        return TrainConfig(
            preset="blackwell-384-l6",
            num_envs=4096,
            rollout_steps=64,
            total_updates=5725,
            minibatch_size=16384,
            lr=2.5e-4,
            weight_decay=1e-3,
            warmup_updates=50,
            rnad_eta=0.025,
            rnad_sync_every=50,
            d_model=384,
            n_heads=6,
            n_layers=6,
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path="checkpoints/pt_bw_d384_l6_univ",
        )
    if preset == "blackwell-512":
        return TrainConfig(
            preset="blackwell-512",
            num_envs=4096,
            rollout_steps=64,
            total_updates=2000,
            minibatch_size=16384,
            d_model=512,
            n_heads=8,
            n_layers=6,
            save_path="checkpoints/pt_bw_d512_v50",
        )
    if preset == "blackwell-v6-prep":
        return TrainConfig(
            preset="blackwell-v6-prep",
            num_envs=2048,
            rollout_steps=128,
            total_updates=5725,
            minibatch_size=16384,
            lr=2.5e-4,
            lr_schedule="wsd",
            weight_decay=1e-3,
            warmup_updates=50,
            gamma=1.0,
            ent_coef=0.015,
            ent_coef_end=0.004,
            rnad_eta=0.025,
            rnad_eta_end=0.005,
            rnad_sync_every=50,
            reg_ema_tau=0.02,
            sp_only_value_loss=True,
            pwin_z_weight=0.75,
            d_model=384,
            n_heads=6,
            n_layers=6,
            optimizer="sliced-muon",
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path="checkpoints/pt_bw_d384_l6_v6_prep",
        )
    if preset == "blackwell-v6":
        return TrainConfig(
            preset="blackwell-v6",
            num_envs=2048,
            rollout_steps=128,
            total_updates=5725,
            minibatch_size=16384,
            lr=2.5e-4,
            lr_schedule="wsd",
            weight_decay=1e-2,
            warmup_updates=50,
            gamma=1.0,
            ent_coef=0.015,
            ent_coef_end=None,
            rnad_eta=0.025,
            rnad_eta_end=None,
            rnad_sync_every=50,
            reg_ema_tau=0.0,
            sp_only_value_loss=True,
            pwin_z_weight=0.50,
            d_model=384,
            n_heads=6,
            n_layers=6,
            use_relu_sq=True,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            id_dropout=0.0,
            optimizer="adamw",
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal_v6.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path="checkpoints/pt_bw_d384_l6_v6",
        )
    if preset == "blackwell-v8":
        return TrainConfig(
            preset="blackwell-v8",
            arch="v6",
            num_envs=2048,
            rollout_steps=128,
            total_updates=5725,
            minibatch_size=16384,
            ppo_epochs=2,
            ppg_every=0,
            lr=2.5e-4,
            lr_schedule="wsd",
            weight_decay=1e-2,
            warmup_updates=50,
            gamma=1.0,
            gae_lambda=0.95,
            ent_coef=0.015,
            ent_coef_end=0.004,
            rnad_eta=0.025,
            rnad_eta_end=0.008,
            rnad_sync_every=50,
            reg_ema_tau=0.0,
            sp_only_value_loss=True,
            pwin_z_weight=0.50,
            use_critic_opp_hand=True,
            deferred_mc_value=True,
            d_model=384,
            n_heads=6,
            n_layers=6,
            use_relu_sq=True,
            ffn_mult=3,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            id_dropout=0.0,
            optimizer="adamw",
            attn_backend="hybrid",
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal_v6.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path="checkpoints/pt_bw_d384_l6_v8",
        )
    if preset == "blackwell-v7":
        return TrainConfig(
            preset="blackwell-v7",
            arch="v7",
            num_envs=2048,
            rollout_steps=128,
            total_updates=5725,
            minibatch_size=16384,
            ppo_epochs=1,
            ppg_every=4,
            ppg_beta_kl=1.0,
            lr=2.5e-4,
            lr_schedule="wsd",
            weight_decay=1e-2,
            warmup_updates=50,
            gamma=1.0,
            ent_coef=0.015,
            ent_coef_end=0.004,
            rnad_eta=0.025,
            rnad_eta_end=0.008,
            rnad_sync_every=50,
            reg_ema_tau=0.0,
            sp_only_value_loss=True,
            pwin_z_weight=0.50,
            d_model=384,
            n_heads=6,
            n_layers=6,
            use_relu_sq=True,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            id_dropout=0.12,
            attn_backend="hybrid",
            compile_mode="default",
            optimizer="sliced-soap",
            soap_freq=10,
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal_v6.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path="checkpoints/pt_bw_d384_l6_v7",
        )
    if preset == "blackwell-v8-unified":
        return TrainConfig(
            preset="blackwell-v8-unified",
            arch="v7",
            num_envs=2048,
            rollout_steps=128,
            total_updates=4500,
            minibatch_size=16384,
            ppo_epochs=1,
            ppg_every=4,
            ppg_beta_kl=1.0,
            lr=2.5e-4,
            lr_schedule="wsd",
            weight_decay=1e-2,
            warmup_updates=50,
            gamma=1.0,
            gae_lambda=0.95,
            ent_coef=0.015,
            ent_coef_end=0.004,
            rnad_eta=0.025,
            rnad_eta_end=0.008,
            rnad_sync_every=50,
            reg_ema_tau=0.0,
            sp_only_value_loss=True,
            pwin_z_weight=0.50,
            use_critic_opp_hand=True,
            deferred_mc_value=True,
            d_model=384,
            n_heads=6,
            n_layers=6,
            use_relu_sq=True,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            id_dropout=0.12,
            attn_backend="hybrid",
            compile_mode="default",
            optimizer="sliced-soap",
            soap_freq=10,
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal_v6.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path="checkpoints/pt_bw_d384_l6_v8_unified",
        )
    if preset in ("blackwell-v9-fast", "blackwell-v9-base", "blackwell-v9-deep"):
        is_fast = preset == "blackwell-v9-fast"
        is_deep = preset == "blackwell-v9-deep"
        return TrainConfig(
            preset=preset,
            arch="v9",
            num_envs=2048,
            rollout_steps=128,
            total_updates=800 if is_fast else 7630,
            minibatch_size=16384,
            grad_accum=1,
            ppo_epochs=1,
            ppg_every=4,
            ppg_beta_kl=1.0,
            lr=2.5e-4,
            lr_schedule="wsd",
            weight_decay=1e-2,
            warmup_updates=50,
            gamma=1.0,
            gae_lambda=0.95,
            ent_coef=0.015,
            ent_coef_end=0.004,
            rnad_eta=0.025,
            rnad_eta_end=0.008,
            rnad_sync_every=50,
            reg_ema_tau=0.0,
            sp_only_value_loss=True,
            pwin_z_weight=0.50,
            use_critic_opp_hand=True,
            deferred_mc_value=True,
            d_model=256 if is_fast else 384,
            n_heads=4 if is_fast else 6,
            n_layers=4 if is_fast else (8 if is_deep else 6),
            use_relu_sq=True,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            id_dropout=0.0,
            attn_backend="hybrid",
            compile_mode="default",
            optimizer="sliced-soap",
            soap_freq=20,
            use_block_attnres=False,
            attnres_groups=4,
            v9_curriculum=True,
            use_gts_ir_net=False,
            id_soft_cap_radius=1.5,
            id_emb_wd=0.08,
            ppg_id_dropout=0.30,
            ppg_char_id_dropout=0.15,
            ppg_ir_slot_dropout=0.0,
            lethal_mine_cap=64,
            pfsp_pool_size=24,
            pfsp_snapshot_every=35,
            pfsp_switch_every=4,
            eval_every=100,
            eval_games=64,
            save_every=100,
            decks_path="decks/universal_v6.toml",
            mix_random=0.05,
            mutate_ratio=0.15,
            save_path=(
                "checkpoints/pt_bw_v9_fast"
                if is_fast
                else ("checkpoints/pt_bw_d384_l8_v9_deep" if is_deep else "checkpoints/pt_bw_d384_l6_v9_base")
            ),
        )
    if preset == "blackwell-v11-deep":
        return replace(
            preset_config("blackwell-v9-deep"),
            preset="blackwell-v11-deep",
            total_updates=10300,
            use_sheaf_equip=False,
            use_full_bus96=False,
            use_r0_deck_compiler=False,
            use_adt_modes=False,
            use_simple_deck_pool=True,
            use_isotropic_96=False,
            use_peri_ln=False,
            r0_aux_coef=0.0,
            ppg_deferred_anchor=True,
            preserve_bc_on_kl_stop=True,
            resume_continuous_hp_shaping=True,
            pfsp_fp32_snapshots=True,
            save_path="checkpoints/pt_bw_d384_l8_v11_deep",
        )
    if preset == "blackwell-v10-p1-fast":
        base = preset_config("blackwell-v9-fast")
        return replace(
            base,
            preset=preset,
            use_iaac_pwin_teacher=True,
            sp_only_value_loss=False,
            stratify_adv_by_sp=True,
            save_path="checkpoints/pt_bw_v10_p1_fast",
        )
    if preset == "blackwell-v10-p3-fast":
        base = preset_config("blackwell-v10-fast")
        return replace(
            base,
            preset=preset,
            schema_version=10,
            use_v10_bus_tables=True,
            save_path="checkpoints/pt_bw_v10_p3_fast",
        )
    if preset in ("blackwell-v10-fast", "blackwell-v10-base", "blackwell-v10-deep"):
        v9_name = preset.replace("-v10-", "-v9-")
        base = preset_config(v9_name)
        return replace(
            base,
            preset=preset,
            sp_only_value_loss=False,
            use_iaac_pwin_teacher=True,
            r0_balance_seats=True,
            ppg_deferred_anchor=True,
            preserve_bc_on_kl_stop=True,
            stratify_adv_by_sp=True,
            resume_continuous_hp_shaping=True,
            mask_adt_entropy=True,
            pfsp_fp32_snapshots=True,
            save_path=base.save_path.replace("_v9_", "_v10_"),
        )
    raise ValueError(f"Unknown preset: {preset}")


def _build_net_cfg(cfg: TrainConfig) -> AnyNetCfg:
    if cfg.arch == "v12":
        return RetaimNetV12Config(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            use_relu_sq=cfg.use_relu_sq,
            ffn_mult=cfg.ffn_mult,
            actor_h3_blocks=cfg.actor_h3_blocks,
            critic_h3_blocks=cfg.critic_h3_blocks,
            attn_backend=cfg.attn_backend,
            use_full_bus128=cfg.use_full_bus128,
            id_soft_cap_radius=cfg.id_soft_cap_radius,
            privileged_dim=V12_PRIVILEGED_DIM,
            use_peri_ln=cfg.use_peri_ln,
            schema_version=12,
            use_factored_mulligan=cfg.use_factored_mulligan,
            static_sem_v12_path=cfg.static_sem_v12_path,
            gts_bus_v12_path=cfg.gts_bus_v12_path,
        )
    if cfg.arch == "v9":
        pdim = int(native.V10_PRIVILEGED_DIM) if cfg.schema_version == 10 else PRIVILEGED_DIM
        return RetaimNetV9Config(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            use_relu_sq=cfg.use_relu_sq,
            ffn_mult=cfg.ffn_mult,
            actor_h3_blocks=cfg.actor_h3_blocks,
            critic_h3_blocks=cfg.critic_h3_blocks,
            attn_backend=cfg.attn_backend,
            use_gts_ir_net=cfg.use_gts_ir_net,
            use_block_attnres=cfg.use_block_attnres,
            attnres_groups=cfg.attnres_groups,
            use_full_bus96=cfg.use_full_bus96,
            use_r0_deck_compiler=cfg.use_r0_deck_compiler,
            use_adt_modes=cfg.use_adt_modes,
            use_sheaf_equip=cfg.use_sheaf_equip,
            use_simple_deck_pool=cfg.use_simple_deck_pool,
            use_isotropic_96=cfg.use_isotropic_96,
            use_peri_ln=cfg.use_peri_ln,
            deck_dropout=cfg.deck_dropout,
            id_soft_cap_radius=cfg.id_soft_cap_radius,
            use_critic_opp_hand=cfg.use_critic_opp_hand,
            schema_version=cfg.schema_version,
            privileged_dim=pdim,
            use_v10_bus_tables=(cfg.use_v10_bus_tables or cfg.schema_version == 10),
        )
    if cfg.arch == "v7":
        return RetaimNetV7Config.v7_locked(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            use_relu_sq=cfg.use_relu_sq,
            ffn_mult=cfg.ffn_mult,
            actor_h3_blocks=cfg.actor_h3_blocks,
            critic_h3_blocks=cfg.critic_h3_blocks,
            id_dropout=cfg.id_dropout,
            attn_backend=cfg.attn_backend,
            use_critic_opp_hand=cfg.use_critic_opp_hand,
        )
    return RetaimNetConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        use_relu_sq=cfg.use_relu_sq,
        ffn_mult=cfg.ffn_mult,
        actor_h3_blocks=cfg.actor_h3_blocks,
        critic_h3_blocks=cfg.critic_h3_blocks,
        id_dropout=cfg.id_dropout,
        attn_backend=cfg.attn_backend,
        use_critic_opp_hand=cfg.use_critic_opp_hand,
    )


def _build_net(net_cfg: AnyNetCfg) -> AnyNet:
    if isinstance(net_cfg, RetaimNetV12Config):
        return RetaimNetV12(net_cfg)
    if isinstance(net_cfg, RetaimNetV9Config):
        return RetaimNetV9(net_cfg)
    if isinstance(net_cfg, RetaimNetV7Config):
        return RetaimNetV7(net_cfg)
    return RetaimNet(net_cfg)


def _export_ckpt(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    net_cfg: AnyNetCfg,
    dtype: torch.dtype = torch.float32,
) -> None:
    if isinstance(net_cfg, RetaimNetV12Config):
        export_safetensors_v12(state_dict, path, net_cfg, dtype=dtype)
    elif isinstance(net_cfg, RetaimNetV9Config):
        export_safetensors_v9(state_dict, path, net_cfg, dtype=dtype, bake_serving=True)
    elif isinstance(net_cfg, RetaimNetV7Config):
        export_safetensors_v7(state_dict, path, net_cfg, dtype=dtype)
    else:
        export_safetensors(state_dict, path, net_cfg, dtype=dtype)


def _load_and_verify_ckpt(
    path: str | Path,
    net_cfg: AnyNetCfg,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    if isinstance(net_cfg, RetaimNetV12Config):
        sd, _meta = load_and_verify_safetensors_v12(path, net_cfg, device=device, dtype=dtype)
        return sd
    if isinstance(net_cfg, RetaimNetV9Config):
        sd, _meta = load_and_verify_safetensors_v9(path, net_cfg, device=device, dtype=dtype)
        return sd
    if isinstance(net_cfg, RetaimNetV7Config):
        return load_and_verify_safetensors_v7(path, net_cfg, device=device, dtype=dtype)
    return load_and_verify_safetensors(path, net_cfg, device=device, dtype=dtype)


def _arch_name_for_cfg(net_cfg: AnyNetCfg) -> str:
    if isinstance(net_cfg, RetaimNetV12Config):
        return ARCH_V12_NAME
    if isinstance(net_cfg, RetaimNetV9Config):
        return ARCH_V9_NAME
    return ARCH_V7_NAME if isinstance(net_cfg, RetaimNetV7Config) else native.ARCH_NAME


def _export_v9_ema_serving(
    raw_model: RetaimNetV9,
    ema_params: list[torch.Tensor],
    path: str | Path,
    net_cfg: RetaimNetV9Config,
    *,
    sidecar_path: str | Path | None = None,
) -> None:
    """Export EMA serving `.safetensors` with EMA `gts_encoder` baked and `id_emb` soft-capped."""
    ema_sd: dict[str, torch.Tensor] = {}
    enc_sd: dict[str, torch.Tensor] = {}
    for (name, _), ema_p in zip(raw_model.named_parameters(), ema_params):
        if name.startswith("gts_encoder."):
            enc_sd[name.removeprefix("gts_encoder.")] = ema_p.detach().to(device="cpu", dtype=torch.float32)
        if any(name.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES):
            continue
        t = ema_p.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if name == "id_emb.weight" and net_cfg.id_soft_cap_radius > 0.0:
            t = radial_soft_cap(t, net_cfg.id_soft_cap_radius).contiguous()
        ema_sd[name] = t

    schema_h: int | None = None
    prefix_h: int | None = None
    vocab_h: str | None = None
    vocab_act_len: int | None = None
    if raw_model.gts_encoder is not None and enc_sd:
        enc_cpu = GtsIrNet(
            d_ir=raw_model.gts_encoder.d_ir,
            d_out=raw_model.gts_encoder.d_out,
            vocab_size=raw_model.gts_encoder.vocab_size,
        ).eval()
        enc_cpu.load_state_dict(enc_sd, strict=True)
        with torch.no_grad():
            baked = enc_cpu(raw_model.static_sem.detach().cpu(), ir_slot_dropout=0.0, return_hidden=False)
            assert isinstance(baked, torch.Tensor)
            ema_sd["gts_sem.weight"] = baked.contiguous()
        schema_h = enc_cpu.gts_ir_schema_hash
        prefix_h = enc_cpu.vocab_prefix_hash
        vocab_h = f"{enc_cpu.vocab_hash:#018x}"
        vocab_act_len = enc_cpu.vocab_active_len
        if sidecar_path is not None:
            from .gts_ir_net import export_gts_encoder_sidecar

            export_gts_encoder_sidecar(enc_cpu, sidecar_path)

    from safetensors.torch import save_file as _st_save_ema

    meta = net_cfg.metadata_dict(
        id_emb_baked=True,
        gts_ir_schema_hash=schema_h,
        vocab_prefix_hash=prefix_h,
        vocab_hash=vocab_h,
        vocab_active_len=vocab_act_len,
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    _st_save_ema(ema_sd, str(tmp), metadata=meta)
    os.replace(tmp, p)


def _verify_attention_backward_any(
    net_cfg: AnyNetCfg,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> None:
    if isinstance(net_cfg, RetaimNetV12Config):
        if device.type != "cuda":
            return
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(0)
            bsz = 16
            obs = torch.randn((bsz, V12_ACTOR_OBS_DIM), device=device, dtype=torch.float32)
            tok = torch.randint(0, 100, (bsz, V12_NUM_ENTITY_TOKENS), device=device, dtype=torch.int32)
            eq = torch.randint(0, 50, (bsz, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
            priv = torch.randn((bsz, net_cfg.privileged_dim), device=device, dtype=torch.float32)
            mask = torch.ones((bsz, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
            mb = torch.randint(0, 100, (bsz, V12_MY_PILE_BAG_SLOTS), device=device, dtype=torch.int32)
            ob = torch.randint(0, 100, (bsz, V12_OPP_PLAYED_BAG_SLOTS), device=device, dtype=torch.int32)
            m_tst = RetaimNetV12(net_cfg).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = m_tst.forward_all(obs, tok, eq, priv, mask, my_pile_bag_ids=mb, opp_played_bag_ids=ob)
                loss = (
                    out.log_probs.mean()
                    + out.v_oracle_logits.square().mean()
                    + out.p_win_logit.square().mean()
                    + out.belief_pred.square().mean()
                )
            loss.backward()
            for name, p in m_tst.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"Non-finite gradient in v12 `{name}` with attn_backend={net_cfg.attn_backend}")
        return
    if isinstance(net_cfg, RetaimNetV9Config):
        if device.type != "cuda":
            return
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(0)
            bsz = 16
            obs = torch.randn((bsz, ACTOR_OBS_DIM), device=device, dtype=torch.float32)
            tok = torch.randint(0, 100, (bsz, NUM_ENTITY_TOKENS), device=device, dtype=torch.int32)
            eq = torch.randint(0, 50, (bsz, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
            priv = torch.randn((bsz, net_cfg.privileged_dim), device=device, dtype=torch.float32)
            mask = torch.ones((bsz, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
            md = torch.randint(1, 500, (bsz, MY_DECK_SLOTS), device=device, dtype=torch.int32)
            m_ref = RetaimNetV9(replace(net_cfg, attn_backend="math")).to(device)
            m_tst = RetaimNetV9(net_cfg).to(device)
            m_tst.load_state_dict(m_ref.state_dict())

            def run_v9(m: RetaimNetV9) -> dict[str, torch.Tensor]:
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = m.forward_all(obs, tok, eq, priv, mask, my_deck_ids=md, use_live_encoder=True)
                    loss = (
                        out.log_probs.mean()
                        + out.v_oracle_logits.square().mean()
                        + out.oracle_win_iaac_logit.square().mean()
                        + out.p_win_logit.square().mean()
                        + out.belief_pred.square().mean()
                        + out.nrs_pred.square().mean()
                    )
                    if out.belief_static is not None:
                        loss = loss + out.belief_static.square().mean()
                    if out.mode_probs is not None:
                        loss = loss - 0.005 * adt_mode_entropy(out.mode_probs).mean()
                loss.backward()
                return {n: p.grad.detach().float() for n, p in m.named_parameters() if p.grad is not None}

            g_ref = run_v9(m_ref)
            g_tst = run_v9(m_tst)
            max_rel = 0.0
            for name, gr in g_ref.items():
                gt = g_tst[name]
                if not torch.isfinite(gt).all():
                    raise RuntimeError(f"Non-finite gradient in `{name}` with attn_backend={net_cfg.attn_backend}")
                diff = (gt - gr).abs().max().item()
                denom = max(1.0, gr.abs().max().item())
                max_rel = max(max_rel, diff / denom)
            if max_rel > 0.05:
                raise RuntimeError(
                    f"V9 attention backward mismatch vs MATH for backend={net_cfg.attn_backend} "
                    f"dtype={amp_dtype}: max_rel={max_rel:.4f}"
                )
        return
    if not isinstance(net_cfg, RetaimNetV7Config):
        verify_attention_backward(net_cfg, device, amp_dtype)
        return
    if device.type != "cuda":
        return
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(0)
        bsz = 16
        obs = torch.randn((bsz, ACTOR_OBS_DIM), device=device, dtype=torch.float32)
        tok = torch.randint(0, 100, (bsz, NUM_ENTITY_TOKENS), device=device, dtype=torch.int32)
        eq = torch.randint(0, 50, (bsz, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
        priv = torch.randn((bsz, PRIVILEGED_DIM), device=device, dtype=torch.float32)
        mask = torch.ones((bsz, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)

        m_ref = RetaimNetV7(RetaimNetV7Config(**{**net_cfg.__dict__, "attn_backend": "math"})).to(device)
        m_tst = RetaimNetV7(net_cfg).to(device)
        m_tst.load_state_dict(m_ref.state_dict())

        def run_once(m: RetaimNetV7) -> dict[str, torch.Tensor]:
            torch.manual_seed(1234)
            torch.cuda.manual_seed_all(1234)
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = m.forward_all(obs, tok, eq, priv, mask)
                loss = (
                    out.log_probs.mean()
                    + out.v_oracle_logits.square().mean()
                    + out.p_win_logit.square().mean()
                    + out.belief_pred.square().mean()
                )
                if out.belief_static is not None:
                    loss = loss + out.belief_static.square().mean()
                if out.hji_cbf is not None:
                    loss = loss + out.hji_cbf.square().mean()
                if out.v_jump is not None:
                    loss = loss + out.v_jump.square().mean()
                if out.mode_probs is not None:
                    loss = loss - 0.005 * adt_mode_entropy(out.mode_probs)
            loss.backward()
            return {n: p.grad.detach().float() for n, p in m.named_parameters() if p.grad is not None}

        g_ref = run_once(m_ref)
        g_tst = run_once(m_tst)
        max_rel = 0.0
        for name, gr in g_ref.items():
            gt = g_tst[name]
            if not torch.isfinite(gt).all():
                raise RuntimeError(f"Non-finite gradient in `{name}` with attn_backend={net_cfg.attn_backend}")
            diff = (gt - gr).abs().max().item()
            denom = max(1.0, gr.abs().max().item())
            max_rel = max(max_rel, diff / denom)
        if max_rel > 0.05:
            raise RuntimeError(
                f"V7 attention backward mismatch vs MATH for backend={net_cfg.attn_backend} "
                f"dtype={amp_dtype}: max_rel={max_rel:.4f}"
            )


def ckpt_stem(path: str) -> str:
    for suf in (".safetensors", ".train.pt", ".bpk", ".mpk"):
        if path.endswith(suf):
            return path[: -len(suf)]
    return path


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    p = precision.lower()
    if p in ("bf16", "bfloat16"):
        return torch.bfloat16
    if p in ("f16", "fp16", "half"):
        return torch.float16
    return None


def alloc_step_host_buf(
    count: int,
    is_bf16: bool,
    pin: bool,
    priv_dim: int = PRIVILEGED_DIM,
    schema_version: int = 9,
) -> tuple[dict[str, torch.Tensor], native.StepBufPtrs]:
    is_v12 = int(schema_version) == 12
    obs_dim = V12_ACTOR_OBS_DIM if is_v12 else ACTOR_OBS_DIM
    tok_dim = V12_NUM_ENTITY_TOKENS if is_v12 else NUM_ENTITY_TOKENS
    obs_dtype = torch.bfloat16 if is_bf16 else torch.float32
    kw: dict[str, Any] = {"pin_memory": pin}
    buf = {
        "obs": torch.empty((count, obs_dim), dtype=obs_dtype, **kw),
        "priv": torch.empty((count, priv_dim), dtype=obs_dtype, **kw),
        "tok": torch.empty((count, tok_dim), dtype=torch.int32, **kw),
        "eq": torch.empty((count, CHAR_EQUIP_SLOTS), dtype=torch.int32, **kw),
        "mask": torch.empty((count, ACTION_SPACE_SIZE), dtype=torch.float32, **kw),
        "next_actors": torch.empty((count,), dtype=torch.uint8, **kw),
        "rewards": torch.empty((count,), dtype=torch.float32, **kw),
        "dones": torch.empty((count,), dtype=torch.uint8, **kw),
        "winners": torch.empty((count,), dtype=torch.uint8, **kw),
        "fin_rounds": torch.empty((count,), dtype=torch.uint16, **kw),
        "fin_focus": torch.empty((count,), dtype=torch.uint8, **kw),
        "cur_rounds": torch.empty((count,), dtype=torch.uint16, **kw),
        "cur_hp_diff": torch.empty((count,), dtype=torch.int16, **kw),
        "cur_alive": torch.empty((count,), dtype=torch.uint8, **kw),
        "fin_hp_diff": torch.empty((count,), dtype=torch.int16, **kw),
        "fin_alive": torch.empty((count,), dtype=torch.uint8, **kw),
        "actions_in": torch.empty((count,), dtype=torch.int32, **kw),
        "opp_hand": torch.empty((count, OPP_HAND_SLOTS), dtype=torch.int32, **kw),
        "my_deck": torch.empty((count, MY_DECK_SLOTS), dtype=torch.int32, **kw),
        "cur_nrs": torch.empty((count,), dtype=torch.uint32, **kw),
        "fin_ko_who": torch.empty((count,), dtype=torch.uint8, **kw),
        "fin_ko_round": torch.empty((count,), dtype=torch.uint8, **kw),
        "fin_slice_id": torch.empty((count,), dtype=torch.uint8, **kw),
    }
    mb_ptr = 0
    ob_ptr = 0
    if is_v12:
        buf["my_pile_bag"] = torch.empty((count, V12_MY_PILE_BAG_SLOTS), dtype=torch.int32, **kw)
        buf["opp_played_bag"] = torch.empty((count, V12_OPP_PLAYED_BAG_SLOTS), dtype=torch.int32, **kw)
        mb_ptr = buf["my_pile_bag"].data_ptr()
        ob_ptr = buf["opp_played_bag"].data_ptr()
    ptrs = native.StepBufPtrs(
        count,
        is_bf16,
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
        buf["opp_hand"].data_ptr(),
        buf["my_deck"].data_ptr(),
        buf["cur_nrs"].data_ptr(),
        buf["fin_ko_who"].data_ptr(),
        buf["fin_ko_round"].data_ptr(),
        buf["fin_slice_id"].data_ptr(),
        priv_dim=priv_dim,
        my_pile_bag_ids=mb_ptr,
        opp_played_bag_ids=ob_ptr,
        actor_obs_dim=obs_dim,
        num_entity_tokens=tok_dim,
    )
    return buf, ptrs


def build_optimizers(
    model: AnyNet, cfg: TrainConfig, device: torch.device
) -> tuple[list[torch.optim.Optimizer], list[torch.Tensor]]:
    fused = device.type == "cuda"
    if cfg.arch in ("v9", "v12"):
        muon_groups_raw, _adam_groups_raw = build_sliced_muon_param_groups(
            model,
            lr=cfg.lr,
            momentum=cfg.muon_momentum,
            weight_decay=cfg.weight_decay,
            adamw_lr=cfg.lr,
            adamw_wd=cfg.weight_decay,
        )
        # Re-partition non-SOAP parameters into explicit v9 groups (`gts_encoder`, `id_emb`, other).
        muon_ids = {id(p) for grp in muon_groups_raw for p in grp["params"]}
        trunk_2d = [p for grp in muon_groups_raw for p in grp["params"]]
        enc_decay: list[torch.Tensor] = []
        enc_nodecay: list[torch.Tensor] = []
        id_emb_params: list[torch.Tensor] = []
        other_decay: list[torch.Tensor] = []
        other_nodecay: list[torch.Tensor] = []
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in muon_ids:
                continue
            lname = name.lower()
            is_post_norm = "post_norm" in lname
            is_decay = is_post_norm or (
                p.ndim >= 2 and "emb" not in lname and "norm" not in lname and "bias" not in lname
            )
            if name.startswith("gts_encoder."):
                (enc_decay if is_decay else enc_nodecay).append(p)
            elif name == "id_emb.weight":
                id_emb_params.append(p)
            else:
                (other_decay if is_decay else other_nodecay).append(p)

        v9_adam_groups: list[dict[str, Any]] = []
        if enc_decay:
            v9_adam_groups.append(
                {
                    "params": enc_decay,
                    "lr": cfg.lr * cfg.gts_encoder_lr_scale,
                    "lr_scale": cfg.gts_encoder_lr_scale,
                    "weight_decay": cfg.weight_decay,
                }
            )
        if enc_nodecay:
            v9_adam_groups.append(
                {
                    "params": enc_nodecay,
                    "lr": cfg.lr * cfg.gts_encoder_lr_scale,
                    "lr_scale": cfg.gts_encoder_lr_scale,
                    "weight_decay": 0.0,
                }
            )
        if id_emb_params:
            v9_adam_groups.append(
                {
                    "params": id_emb_params,
                    "lr": cfg.lr,
                    "lr_scale": 1.0,
                    "weight_decay": cfg.id_emb_wd,
                    "is_id_emb": True,
                }
            )
        if other_decay:
            v9_adam_groups.append(
                {
                    "params": other_decay,
                    "lr": cfg.lr,
                    "lr_scale": 1.0,
                    "weight_decay": cfg.weight_decay,
                }
            )
        if other_nodecay:
            v9_adam_groups.append(
                {
                    "params": other_nodecay,
                    "lr": cfg.lr,
                    "lr_scale": 1.0,
                    "weight_decay": 0.0,
                }
            )

        opts: list[torch.optim.Optimizer] = []
        if cfg.optimizer == "sliced-soap":
            soap_groups = [
                {k: v for k, v in grp.items() if k != "momentum"}
                for grp in muon_groups_raw
            ]
            if soap_groups:
                eff_max_precond_dim = cfg.max_precond_dim if cfg.max_precond_dim > 0 else cfg.d_model
                opts.append(
                    # Widening `max_precond_dim` to `2d=768` covers `ffn_mult=2` (`d_ff=768`) but leaves
                    # `ffn_mult=3` (`d_ff=1152`) 1-sided (1152 QR is ~3.375x slower / 2.25x VRAM).
                    SlicedSOAP(
                        soap_groups,
                        lr=cfg.lr,
                        weight_decay=cfg.weight_decay,
                        precondition_frequency=cfg.soap_freq,
                        max_precond_dim=eff_max_precond_dim,
                    )
                )
            if v9_adam_groups:
                opts.append(torch.optim.AdamW(v9_adam_groups, lr=cfg.lr, fused=fused))
            cov = sliced_muon_coverage(model, muon_groups_raw)
            eff_max_precond_dim = cfg.max_precond_dim if cfg.max_precond_dim > 0 else cfg.d_model
            print(
                f"[Retaim-PT] v9 SlicedSOAP(freq={cfg.soap_freq}, max_dim={eff_max_precond_dim}) coverage: "
                f"{cov['muon_params']:,}/{cov['total_params']:,} ({cov['coverage_frac'] * 100:.1f}%) "
                f"| slices={cov['slice_tensor_counts']} | gts_lr_scale={cfg.gts_encoder_lr_scale} id_wd={cfg.id_emb_wd}"
            )
            return opts, trunk_2d
        if cfg.optimizer == "sliced-muon":
            if muon_groups_raw:
                opts.append(
                    SlicedMuon(
                        muon_groups_raw,
                        lr=cfg.lr,
                        momentum=cfg.muon_momentum,
                        weight_decay=cfg.weight_decay,
                        nesterov=True,
                        ns_steps=5,
                    )
                )
            if v9_adam_groups:
                opts.append(torch.optim.AdamW(v9_adam_groups, lr=cfg.lr, fused=fused))
            return opts, trunk_2d
        if cfg.optimizer == "adamw":
            all_adam = [
                {"params": trunk_2d, "lr": cfg.lr, "lr_scale": 1.0, "weight_decay": cfg.weight_decay},
                *v9_adam_groups,
            ]
            return [torch.optim.AdamW(all_adam, lr=cfg.lr, fused=fused)], trunk_2d
        raise ValueError(f"Unsupported optimizer for v9: {cfg.optimizer}")
    trunk_2d: list[torch.Tensor] = []
    adam_decay: list[torch.Tensor] = []
    adam_nodecay: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if classify_param_for_muon(name, p, include_qkv=cfg.muon_include_qkv) > 0:
            trunk_2d.append(p)
        else:
            lname = name.lower()
            if p.ndim >= 2 and "emb" not in lname and "norm" not in lname and "bias" not in lname:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

    if cfg.optimizer == "sliced-soap":
        muon_groups, adam_groups = build_sliced_muon_param_groups(
            model,
            lr=cfg.lr,
            momentum=cfg.muon_momentum,
            weight_decay=cfg.weight_decay,
            adamw_lr=cfg.lr,
            adamw_wd=cfg.weight_decay,
        )
        soap_groups = [
            {k: v for k, v in grp.items() if k != "momentum"}
            for grp in muon_groups
        ]
        opts: list[torch.optim.Optimizer] = []
        if soap_groups:
            eff_max_precond_dim = cfg.max_precond_dim if cfg.max_precond_dim > 0 else cfg.d_model
            opts.append(
                SlicedSOAP(
                    soap_groups,
                    lr=cfg.lr,
                    weight_decay=cfg.weight_decay,
                    precondition_frequency=cfg.soap_freq,
                    max_precond_dim=eff_max_precond_dim,
                )
            )
        if adam_groups:
            opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, fused=fused))
        soap_params = [p for grp in soap_groups for p in grp["params"]]
        cov = sliced_muon_coverage(model, muon_groups)
        print(
            f"[Retaim-PT] SlicedSOAP(freq={cfg.soap_freq}) coverage: {cov['muon_params']:,}/{cov['total_params']:,} "
            f"({cov['coverage_frac'] * 100:.1f}%) | slices={cov['slice_tensor_counts']}"
        )
        return opts, soap_params
    if cfg.optimizer == "sliced-muon":
        muon_groups, adam_groups = build_sliced_muon_param_groups(
            model,
            lr=cfg.lr,
            momentum=cfg.muon_momentum,
            weight_decay=cfg.weight_decay,
            adamw_lr=cfg.lr,
            adamw_wd=cfg.weight_decay,
        )
        opts: list[torch.optim.Optimizer] = []
        if muon_groups:
            opts.append(
                SlicedMuon(
                    muon_groups,
                    lr=cfg.lr,
                    momentum=cfg.muon_momentum,
                    weight_decay=cfg.weight_decay,
                    nesterov=True,
                    ns_steps=5,
                )
            )
        if adam_groups:
            opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, fused=fused))
        muon_params = [p for grp in muon_groups for p in grp["params"]]
        cov = sliced_muon_coverage(model, muon_groups)
        print(
            f"[Retaim-PT] SlicedMuon coverage: {cov['muon_params']:,}/{cov['total_params']:,} "
            f"({cov['coverage_frac'] * 100:.1f}%) | slices={cov['slice_tensor_counts']}"
        )
        return opts, muon_params
    if cfg.optimizer == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError(
                f"torch.optim.Muon requires PyTorch >= 2.9 (found {torch.__version__}). Use --optimizer adamw or upgrade torch."
            )
        opt_muon = torch.optim.Muon(
            trunk_2d,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            momentum=cfg.muon_momentum,
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
        )
        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": cfg.weight_decay})
        if adam_nodecay:
            adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0})
        opt_adam = torch.optim.AdamW(
            adam_groups,
            lr=cfg.lr,
            fused=fused,
        )
        return [opt_muon, opt_adam], trunk_2d
    if cfg.optimizer == "adamw":
        adam_groups = [
            {"params": trunk_2d + adam_decay, "weight_decay": cfg.weight_decay},
        ]
        if adam_nodecay:
            adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0})
        opt = torch.optim.AdamW(
            adam_groups,
            lr=cfg.lr,
            fused=fused,
        )
        return [opt], trunk_2d
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def _record_nan_grad_skip(nan_count_gpu: torch.Tensor, gn: torch.Tensor) -> torch.Tensor:
    """Record a non-finite grad norm into `nan_count_gpu` without a CPU sync; returns `isfinite`."""
    is_fin = torch.isfinite(gn)
    nan_count_gpu.add_((~is_fin).to(torch.int32))
    return is_fin


def _check_nan_skips_abort(nan_count_gpu: torch.Tensor, update: int, limit: int = 5) -> int:
    """Sync cumulative PPO+PPG non-finite skip counter once per phase and abort at `>= limit`."""
    skips = int(nan_count_gpu.item())
    if skips >= limit:
        raise RuntimeError(
            f"Aborting at upd={update}: {skips} non-finite grad skips in one update"
        )
    return skips


def _zero_sync_step_optimizers(
    optimizers: list[torch.optim.Optimizer],
    found_inf: torch.Tensor,
    *,
    grad_scale: torch.Tensor | None = None,
) -> None:
    """Step all optimizers in lockstep with a device-side `found_inf` scalar (zero `.item()` sync)."""
    for opt in optimizers:
        if not getattr(opt, "_step_supports_amp_scaling", False):
            raise RuntimeError(
                f"{type(opt).__name__} does not support device-side found_inf"
            )
    for opt in optimizers:
        opt.found_inf = found_inf  # type: ignore[attr-defined]
        if grad_scale is not None:
            opt.grad_scale = grad_scale  # type: ignore[attr-defined]
    try:
        for opt in optimizers:
            opt.step()
    finally:
        for opt in optimizers:
            if hasattr(opt, "found_inf"):
                delattr(opt, "found_inf")
            if hasattr(opt, "grad_scale"):
                delattr(opt, "grad_scale")


def _warn_dead_focus_ratio(cfg: TrainConfig) -> str | None:
    """Return a warning message if `--focus-ratio` is non-default while `v9_curriculum=True`."""
    if cfg.v9_curriculum and abs(cfg.focus_ratio - TrainConfig.focus_ratio) > 1e-6:
        return (
            f"[warn] --focus-ratio={cfg.focus_ratio} is ignored when v9_curriculum=True "
            "(focus decks are drawn in Slice 3 via v9_slice_probs[3])."
        )
    return None


def _warn_dead_mix_random(cfg: TrainConfig) -> str | None:
    """Return a warning message if `--mix-random` or `--focus-decks` conflicts with `v9_curriculum=True`."""
    if not cfg.v9_curriculum:
        return None
    warnings: list[str] = []
    if cfg.mix_random > 0.0:
        warnings.append(
            f"[warn] --mix-random={cfg.mix_random} is ignored when v9_curriculum=True "
            "(spawn_match_v9 uses v9_slice_probs and does not sample mix_random)."
        )
    if cfg.focus_decks_path is not None:
        warnings.append(
            f"[warn] --focus-decks={cfg.focus_decks_path} is paired with v9_curriculum=True "
            "(drawn only in Slice 3 with prob v9_slice_probs[3]="
            f"{cfg.v9_slice_probs[3]:.3f}; pass --no-v9-curriculum to use --focus-ratio={cfg.focus_ratio})."
        )
    return "\n".join(warnings) if warnings else None


def _fp8_module_filter(mod: nn.Module, fqn: str, use_relu_sq: bool) -> bool:
    """Filter eligible Linear layers for torchao Float8 training (exempting ReLU^2 FFN down-proj)."""
    if not isinstance(mod, nn.Linear) or not fqn.startswith("blocks."):
        return False
    if use_relu_sq and fqn.endswith((".relu_fc2", ".ffn_down")):
        return False
    return (
        mod.in_features >= 256
        and mod.out_features >= 256
        and mod.in_features % 32 == 0
        and mod.out_features % 32 == 0
    )


def maybe_enable_fp8_(model: AnyNet, cfg: TrainConfig, device: torch.device) -> None:
    if not cfg.fp8:
        return
    if device.type != "cuda":
        print("[warn] --fp8 ignored on non-CUDA device")
        return
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError as exc:
        raise RuntimeError(
            "--fp8 requires torchao (install via `uv sync --extra fp8`)"
        ) from exc

    convert_to_float8_training(
        model,
        config=Float8LinearConfig.from_recipe_name(cfg.fp8_recipe),
        module_filter_fn=lambda mod, fqn: _fp8_module_filter(mod, fqn, cfg.use_relu_sq),
    )
    print(f"[Retaim-PT] Enabled torchao Float8Linear ({cfg.fp8_recipe}) on blocks.* Linear>=256")


def _sample_gumbel_argmax(log_probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Exact Gumbel-max trick in FP32 avoiding NaN at `-1e9` masked entries
    u = torch.empty_like(log_probs, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    acts = torch.argmax(log_probs + gumbel, dim=-1)
    chosen_lp = log_probs.gather(1, acts.unsqueeze(1)).squeeze(1)
    return acts.to(torch.int32), chosen_lp


def _compute_hji_downside_targets(
    val_tn: torch.Tensor,
    ret_tn: torch.Tensor,
    actor_tn: torch.Tensor,
    done_tn: torch.Tensor,
) -> torch.Tensor:
    """Compute 8-horizon perspective-aligned downside value targets `[T*N, 8]` on device (zero host sync)."""
    t_steps, n_envs = val_tn.shape
    horizons = (1, 2, 3, 4, 6, 8, 12, 16)
    max_h = min(horizons[-1], max(1, t_steps - 1))
    cur_min = torch.minimum(val_tn, ret_tn)
    alive_ep = torch.ones((t_steps, n_envs), device=val_tn.device, dtype=torch.bool)
    out = torch.empty((t_steps, n_envs, HJI_CBF_DIM), device=val_tn.device, dtype=torch.float32)
    h_ptr = 0
    for step in range(1, max_h + 1):
        alive_ep = alive_ep & (~done_tn.roll(-(step - 1), dims=0))
        valid = alive_ep.clone()
        valid[t_steps - step :] = False
        v_fut = val_tn.roll(-step, dims=0)
        same_act = actor_tn == actor_tn.roll(-step, dims=0)
        v_aligned = torch.where(same_act, v_fut, -v_fut)
        cur_min = torch.where(valid, torch.minimum(cur_min, v_aligned), cur_min)
        while h_ptr < HJI_CBF_DIM and horizons[h_ptr] == step:
            out[:, :, h_ptr] = cur_min
            h_ptr += 1
    while h_ptr < HJI_CBF_DIM:
        out[:, :, h_ptr] = cur_min
        h_ptr += 1
    return out.reshape(t_steps * n_envs, HJI_CBF_DIM)


def _compute_v7_structured_aux_loss(
    out: Any,
    priv_f32: torch.Tensor,
    belief_col_w: torch.Tensor,
    v_old: torch.Tensor,
    ret: torch.Tensor,
    lm: torch.Tensor,
    lm_denom: torch.Tensor,
    downside_tgt: torch.Tensor | None,
    val_mask: torch.Tensor | None = None,
    val_denom: torch.Tensor | None = None,
    mask_adt_entropy: bool = False,
) -> torch.Tensor | None:
    """Compute optional `RetaimNetV7` structured auxiliary losses (strict zero-op `None` for v6)."""
    belief_static = getattr(out, "belief_static", None)
    v_jump = getattr(out, "v_jump", None)
    hji_cbf = getattr(out, "hji_cbf", None)
    mode_probs = getattr(out, "mode_probs", None)
    if belief_static is None and v_jump is None and hji_cbf is None and mode_probs is None:
        return None

    loss: torch.Tensor | None = None

    def _add(term: torch.Tensor) -> None:
        nonlocal loss
        loss = term if loss is None else (loss + term)

    vm = val_mask if val_mask is not None else lm
    vd = val_denom if val_denom is not None else lm_denom

    if belief_static is not None:
        bs_h32 = F.smooth_l1_loss(belief_static[:, :32], priv_f32[:, :32], beta=1.0, reduction="none")
        bs_dice_row = (bs_h32 * belief_col_w).sum(dim=1)
        bs_bkt_row = F.binary_cross_entropy_with_logits(
            belief_static[:, 32:], priv_f32[:, 32:], reduction="none"
        ).mean(dim=1)
        _add(V7_BELIEF_STATIC_COEF * (((bs_dice_row + bs_bkt_row) * lm).sum() / lm_denom))

    if v_jump is not None:
        v_jump_tgt = ret - v_old
        _add(V7_V_JUMP_COEF * (((v_jump - v_jump_tgt).square() * vm).sum() / vd))

    if hji_cbf is not None:
        ds_tgt = (
            downside_tgt
            if downside_tgt is not None
            else torch.minimum(v_old, ret).unsqueeze(1).expand_as(hji_cbf)
        )
        vm_col = vm.unsqueeze(1)
        hji_scale = float(hji_cbf.shape[0]) / vd
        _add(
            V7_HJI_CBF_COEF
            * expectile_loss(hji_cbf * vm_col, ds_tgt * vm_col, tau=V7_HJI_CBF_TAU)
            * hji_scale
        )

    if mode_probs is not None:
        _add(-V7_ADT_ENT_COEF * adt_mode_entropy(mode_probs, mask=lm if mask_adt_entropy else None).mean())

    return loss


class R0EpisodeBuffer:
    """Bounded CPU ring buffer of finished-episode R0 opening states for `v9` PPG aux."""

    def __init__(
        self,
        num_envs: int,
        max_cap: int = 8192,
        *,
        balance_seats: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.max_cap = max_cap
        self.balance_seats = bool(balance_seats)
        self._cur_tok: list[torch.Tensor | None] = [None] * num_envs
        self._cur_md: list[torch.Tensor | None] = [None] * num_envs
        self._cur_actor: list[int] = [0] * num_envs
        self._cur_tok_pair: list[list[torch.Tensor | None]] = [[None, None] for _ in range(num_envs)]
        self._cur_md_pair: list[list[torch.Tensor | None]] = [[None, None] for _ in range(num_envs)]
        self._pending: set[int] = set(range(num_envs))
        self._rows: list[tuple[torch.Tensor, torch.Tensor, int, int, int, int]] = []
        self._write_idx: int = 0

    def __len__(self) -> int:
        return len(self._rows)

    def _push_row(self, rec: tuple[torch.Tensor, torch.Tensor, int, int, int, int]) -> None:
        if len(self._rows) < self.max_cap:
            self._rows.append(rec)
        else:
            self._rows[self._write_idx] = rec
            self._write_idx = (self._write_idx + 1) % self.max_cap

    def capture_start(
        self,
        env_idx: int,
        tok: torch.Tensor,
        md: torch.Tensor,
        actor: int,
    ) -> None:
        if self.balance_seats:
            seat = int(actor) & 1
            if self._cur_tok_pair[env_idx][seat] is None:
                self._cur_tok_pair[env_idx][seat] = tok[:6].detach().to(device="cpu", dtype=torch.int32, copy=True)
                self._cur_md_pair[env_idx][seat] = md.detach().to(device="cpu", dtype=torch.int32, copy=True)
            if (
                self._cur_tok_pair[env_idx][0] is not None
                and self._cur_tok_pair[env_idx][1] is not None
            ):
                self._pending.discard(env_idx)
            return
        if self._cur_tok[env_idx] is None:
            self._cur_tok[env_idx] = tok[:6].detach().to(device="cpu", dtype=torch.int32, copy=True)
            self._cur_md[env_idx] = md.detach().to(device="cpu", dtype=torch.int32, copy=True)
            self._cur_actor[env_idx] = int(actor)
            self._pending.discard(env_idx)

    def finish_env(
        self,
        env_idx: int,
        winner: int,
        fin_round: int,
        ko_who: int,
        *,
        record: bool = True,
        learner_seat: int | None = None,
    ) -> None:
        if self.balance_seats:
            if record:
                seats = (0, 1) if learner_seat is None else (int(learner_seat) & 1,)
                for seat in seats:
                    tok_s = self._cur_tok_pair[env_idx][seat]
                    md_s = self._cur_md_pair[env_idx][seat]
                    if tok_s is not None and md_s is not None:
                        self._push_row((tok_s, md_s, seat, int(winner), int(fin_round), int(ko_who)))
            self._cur_tok_pair[env_idx][0] = None
            self._cur_tok_pair[env_idx][1] = None
            self._cur_md_pair[env_idx][0] = None
            self._cur_md_pair[env_idx][1] = None
            self._pending.add(env_idx)
            return
        tok0 = self._cur_tok[env_idx]
        md0 = self._cur_md[env_idx]
        if record and tok0 is not None and md0 is not None:
            self._push_row(
                (
                    tok0,
                    md0,
                    self._cur_actor[env_idx],
                    int(winner),
                    int(fin_round),
                    int(ko_who),
                )
            )
        self._cur_tok[env_idx] = None
        self._cur_md[env_idx] = None
        self._pending.add(env_idx)

    def sample_batch(self, batch_size: int, device: torch.device, rng: random.Random) -> dict[str, torch.Tensor] | None:
        if not self._rows:
            return None
        k = min(batch_size, len(self._rows))
        idxs = rng.sample(range(len(self._rows)), k) if k < len(self._rows) else list(range(len(self._rows)))
        rows = [self._rows[i] for i in idxs]
        tok = torch.stack([r[0] for r in rows], dim=0).to(device)
        md = torch.stack([r[1] for r in rows], dim=0).to(device)
        z_r0 = torch.tensor(
            [0.5 if r[3] > 1 else (1.0 if r[3] == r[2] else 0.0) for r in rows],
            dtype=torch.float32,
            device=device,
        )
        speed_tgt = torch.tensor(
            [max(1, min(10, r[4])) / 10.0 for r in rows],
            dtype=torch.float32,
            device=device,
        )
        ko_tgt = torch.tensor(
            [0 if r[5] == r[2] else (1 if r[5] == (1 - r[2]) else 2) for r in rows],
            dtype=torch.long,
            device=device,
        )
        return {
            "tok": tok,
            "md": md,
            "z": z_r0,
            "speed": speed_tgt,
            "ko": ko_tgt,
        }


def _compute_next_round_nrs_targets(
    cur_nrs: torch.Tensor,
    cur_round: torch.Tensor,
    dones: torch.Tensor,
) -> torch.Tensor:
    """Build per-step next-round Action-Start NRS targets `[T, N]` (int32, 30-bit payload).

    Walks backward `t = T - 1 .. 0`, resetting at episode boundaries (`dones[t] != 0`)
    and tracking 2 future Action-Start `(round, packed)` slots per env so each step in
    round `r` predicts the exact Action-Start snapshot of round `r + 1`. Terminal or
    truncated steps without an observed next-round Action-Start receive `0` (phase 0),
    which `_compute_nrs_aux_loss` masks out cleanly.
    """
    t_steps, n_envs = cur_nrs.shape
    out = torch.zeros((t_steps, n_envs), dtype=torch.int32, device=cur_nrs.device)
    r0 = torch.zeros((n_envs,), dtype=torch.int64, device=cur_nrs.device)
    p0 = torch.zeros((n_envs,), dtype=torch.int64, device=cur_nrs.device)
    r1 = torch.zeros((n_envs,), dtype=torch.int64, device=cur_nrs.device)
    p1 = torch.zeros((n_envs,), dtype=torch.int64, device=cur_nrs.device)
    rounds_i64 = cur_round.to(torch.int64)
    nrs_i64 = cur_nrs.to(torch.int64)
    dones_bool = dones != 0
    for t in range(t_steps - 1, -1, -1):
        d_t = dones_bool[t]
        if d_t.any():
            keep = ~d_t
            r0 = torch.where(keep, r0, 0)
            p0 = torch.where(keep, p0, 0)
            r1 = torch.where(keep, r1, 0)
            p1 = torch.where(keep, p1, 0)
        rt = rounds_i64[t]
        nt = nrs_i64[t]
        target_r = rt + 1
        m0 = (r0 == target_r) & (p0 != 0)
        m1 = (~m0) & (r1 == target_r) & (p1 != 0)
        tgt = torch.where(m0, p0, torch.where(m1, p1, 0))
        out[t] = tgt.to(torch.int32)
        is_action = (~d_t) & (((nt >> 24) & 0xF) == PHASE_ACTION)
        if is_action.any():
            same_r = is_action & (r0 == rt)
            diff_r = is_action & (r0 != rt)
            r1 = torch.where(diff_r, r0, r1)
            p1 = torch.where(diff_r, p0, p1)
            r0 = torch.where(diff_r, rt, r0)
            p0 = torch.where(same_r | diff_r, nt, p0)
    return out


def _compute_nrs_aux_loss(
    nrs_pred: torch.Tensor,
    cur_nrs_packed: torch.Tensor,
    actor: torch.Tensor,
    lm: torch.Tensor,
) -> torch.Tensor:
    """5-head perspective-relative Action-Start NRS loss (`[B, 8]` vs packed u32)."""
    pk = cur_nrs_packed.to(torch.int64)
    p0_en = (pk & 0xF).float()
    p1_en = ((pk >> 4) & 0xF).float()
    p0_h = ((pk >> 8) & 0xF).float()
    p1_h = ((pk >> 12) & 0xF).float()
    p0_b = ((pk >> 16) & 0xF).float()
    p1_b = ((pk >> 20) & 0xF).float()
    phase = (pk >> 24) & 0xF
    ko_bits = (pk >> 28) & 0x3

    is_p0 = actor.to(torch.int64) == 0
    my_en = torch.where(is_p0, p0_en, p1_en)
    opp_en = torch.where(is_p0, p1_en, p0_en)
    my_h = torch.where(is_p0, p0_h, p1_h)
    opp_h = torch.where(is_p0, p1_h, p0_h)
    my_b = torch.where(is_p0, p0_b, p1_b)
    opp_b = torch.where(is_p0, p1_b, p0_b)

    ko_me = ((ko_bits == 0) & is_p0) | ((ko_bits == 1) & (~is_p0))
    ko_opp = ((ko_bits == 1) & is_p0) | ((ko_bits == 0) & (~is_p0))
    ko_cls = torch.where(ko_me, 0, torch.where(ko_opp, 1, 2)).long()

    nrs_mask = lm * (phase == PHASE_ACTION).float()
    denom = nrs_mask.sum().clamp_min(1.0)
    l1 = F.smooth_l1_loss(nrs_pred[:, 0], (my_en - opp_en) / 15.0, beta=0.25, reduction="none")
    l2 = F.smooth_l1_loss(nrs_pred[:, 1], (my_h - opp_h) / 10.0, beta=0.25, reduction="none")
    l3 = F.smooth_l1_loss(nrs_pred[:, 2], (my_b - opp_b) / 8.0, beta=0.25, reduction="none")
    l4 = 0.5 * (
        F.smooth_l1_loss(nrs_pred[:, 3], my_en / 15.0, beta=0.25, reduction="none")
        + F.smooth_l1_loss(nrs_pred[:, 4], opp_en / 15.0, beta=0.25, reduction="none")
    )
    l5 = F.cross_entropy(nrs_pred[:, 5:8], ko_cls, reduction="none")
    return (((l1 + l2 + l3 + l4 + l5) * 0.2) * nrs_mask).sum() / denom


def _clip_grads_v9_or_default(
    model: nn.Module,
    raw_model: AnyNet,
    cfg: TrainConfig,
) -> torch.Tensor:
    if isinstance(raw_model, RetaimNetV9) and raw_model.gts_encoder is not None:
        enc_params = [p for p in raw_model.gts_encoder.parameters() if p.grad is not None]
        enc_ids = {id(p) for p in raw_model.gts_encoder.parameters()}
        rest_params = [p for p in model.parameters() if p.grad is not None and id(p) not in enc_ids]
        gn_enc = (
            torch.nn.utils.clip_grad_norm_(enc_params, cfg.gts_encoder_grad_clip)
            if enc_params
            else torch.zeros((), device=next(model.parameters()).device, dtype=torch.float32)
        )
        gn_rest = (
            torch.nn.utils.clip_grad_norm_(rest_params, GLOBAL_GRAD_CLIP_NORM)
            if rest_params
            else torch.zeros((), device=next(model.parameters()).device, dtype=torch.float32)
        )
        return torch.maximum(gn_enc.float(), gn_rest.float())
    return torch.nn.utils.clip_grad_norm_(model.parameters(), GLOBAL_GRAD_CLIP_NORM)


def _compute_ppg_aux_loss(
    model: AnyNet,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    priv: torch.Tensor,
    mask: torch.Tensor,
    tgt: torch.Tensor,
    hl_tgt: torch.Tensor,
    aux_ko_tgt: torch.Tensor,
    aux_surv_tgt: torch.Tensor,
    anchor_lp: torch.Tensor,
    belief_col_w: torch.Tensor,
    vf_coef: float,
    belief_coef: float,
    ppg_beta_kl: float,
    amp_dtype: torch.dtype | None,
    sp_only_value_loss: bool = False,
    pwin_z_weight: float = 0.50,
    downside_tgt: torch.Tensor | None = None,
    opp_hand: torch.Tensor | None = None,
    mc_grounded: torch.Tensor | None = None,
    in_mc_weight: float | torch.Tensor = 1.0,
    my_deck: torch.Tensor | None = None,
    cur_nrs: torch.Tensor | None = None,
    actor_ids: torch.Tensor | None = None,
    ppg_id_dropout: float = 0.0,
    ppg_char_id_dropout: float = 0.0,
    ppg_ir_slot_dropout: float = 0.0,
    nrs_aux_coef: float = 0.125,
    gts_ir_aux_coef: float = 0.05,
    use_iaac_pwin_teacher: bool = False,
    mask_adt_entropy: bool = False,
    my_pile_bag: torch.Tensor | None = None,
    opp_played_bag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lean-PPG auxiliary distillation phase: train critic/belief/EOR while anchoring policy via KL."""
    use_amp = amp_dtype is not None and obs.is_cuda
    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    is_v9 = isinstance(raw_m, RetaimNetV9)
    is_v12 = isinstance(raw_m, RetaimNetV12)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        if is_v12:
            out = model.forward_all(
                obs,
                tok,
                eq,
                priv,
                mask,
                my_pile_bag_ids=my_pile_bag,
                opp_played_bag_ids=opp_played_bag,
            )
        elif is_v9:
            out = model.forward_all(
                obs,
                tok,
                eq,
                priv,
                mask,
                my_deck_ids=my_deck,
                opp_hand_ids=opp_hand,
                use_live_encoder=True,
                ir_slot_dropout=ppg_ir_slot_dropout,
                ppg_id_dropout=ppg_id_dropout,
                ppg_char_id_dropout=ppg_char_id_dropout,
                apply_deck_dropout=True,
            )
        else:
            out = model.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=opp_hand)
    lp = out.log_probs
    v_old = tgt[:, 1]
    ret = tgt[:, 3]
    z_t = tgt[:, 4]
    lm = tgt[:, 5]
    sp = tgt[:, 6]
    aux_valid = tgt[:, 7]
    aux_hp_tgt = tgt[:, 8]

    lm_denom = lm.sum().clamp_min(1.0)
    val_mask = sp if sp_only_value_loss else lm
    val_denom = val_mask.sum().clamp_min(1.0)
    win_mask = (val_mask * mc_grounded) if mc_grounded is not None else val_mask
    win_denom = win_mask.sum().clamp_min(1.0)

    v_log_probs = F.log_softmax(out.v_oracle_logits, dim=1)
    v_oracle_hl_loss = (-(hl_tgt * v_log_probs).sum(dim=1) * val_mask).sum() / val_denom
    oracle_win_loss = (
        (F.binary_cross_entropy_with_logits(out.oracle_win_logit, z_t, reduction="none") * win_mask).sum()
        / win_denom
    ) * in_mc_weight
    v_oracle_loss = v_oracle_hl_loss + 0.5 * oracle_win_loss

    teacher_win_logit = (
        out.oracle_win_iaac_logit
        if (use_iaac_pwin_teacher and is_v9 and opp_hand is not None)
        else out.oracle_win_logit
    )
    p_win_tgt = pwin_z_weight * z_t + (1.0 - pwin_z_weight) * torch.sigmoid(teacher_win_logit.detach())
    v_pub_loss = (
        (F.binary_cross_entropy_with_logits(out.p_win_logit, p_win_tgt, reduction="none") * win_mask).sum()
        / win_denom
    ) * in_mc_weight

    aux_mask = lm * aux_valid
    aux_denom = aux_mask.sum().clamp_min(1.0)
    eor_hp_loss = (F.smooth_l1_loss(out.aux_eor_hp, aux_hp_tgt, beta=1.0, reduction="none") * aux_mask).sum() / aux_denom
    eor_surv_loss = (
        F.binary_cross_entropy_with_logits(out.aux_char_surv, aux_surv_tgt, reduction="none").mean(dim=1) * aux_mask
    ).sum() / aux_denom
    eor_ko_loss = (
        F.binary_cross_entropy_with_logits(out.aux_eor_ko, aux_ko_tgt, reduction="none").mean(dim=1) * aux_mask
    ).sum() / aux_denom
    aux_total_loss = (
        eor_hp_loss * AUX_EOR_HP_COEF
        + eor_surv_loss * AUX_EOR_SURV_COEF
        + eor_ko_loss * AUX_EOR_KO_COEF
    )

    priv_f32 = priv.float()
    h_32 = F.smooth_l1_loss(out.belief_pred[:, :32], priv_f32[:, :32], beta=1.0, reduction="none")
    dice_bag_row = (h_32 * belief_col_w).sum(dim=1)
    bucket_row = F.binary_cross_entropy_with_logits(out.belief_pred[:, 32:], priv_f32[:, 32:], reduction="none").mean(dim=1)
    belief_loss = ((dice_bag_row + bucket_row) * lm).sum() / lm_denom

    # Forward KL(pi_anchor || pi_theta) keeps policy behavior locked while value/belief representations refine
    m_bool = mask > 0.5
    anc_f = torch.where(m_bool, anchor_lp.float(), torch.zeros_like(lp))
    cur_f = torch.where(m_bool, lp.float(), torch.zeros_like(lp))
    anc_p = torch.where(m_bool, torch.exp(anc_f), torch.zeros_like(lp))
    bc_kl = ((anc_p * (anc_f - cur_f)).sum(dim=1) * lm).sum() / lm_denom

    ppg_loss = (
        (v_oracle_loss + v_pub_loss) * vf_coef
        + belief_loss * belief_coef
        + aux_total_loss
        + bc_kl * ppg_beta_kl
    )
    if is_v9:
        iaac_win_loss = (
            (F.binary_cross_entropy_with_logits(out.oracle_win_iaac_logit, z_t, reduction="none") * win_mask).sum()
            / win_denom
        ) * in_mc_weight
        ppg_loss = ppg_loss + (V9_IAAC_WIN_COEF * vf_coef) * iaac_win_loss
        if out.belief_static is not None:
            bs_h32 = F.smooth_l1_loss(out.belief_static[:, :32], priv_f32[:, :32], beta=1.0, reduction="none")
            bs_row = (bs_h32 * belief_col_w).sum(dim=1) + F.binary_cross_entropy_with_logits(
                out.belief_static[:, 32:], priv_f32[:, 32:], reduction="none"
            ).mean(dim=1)
            ppg_loss = ppg_loss + V9_BELIEF_STATIC_COEF * ((bs_row * lm).sum() / lm_denom)
        if out.mode_probs is not None:
            ppg_loss = ppg_loss - V9_ADT_ENT_COEF * adt_mode_entropy(
                out.mode_probs, mask=lm if mask_adt_entropy else None
            ).mean()
        if cur_nrs is not None and actor_ids is not None and nrs_aux_coef > 0.0:
            ppg_loss = ppg_loss + nrs_aux_coef * _compute_nrs_aux_loss(out.nrs_pred, cur_nrs, actor_ids, lm)
        if out.ir_hidden is not None and raw_m.gts_encoder is not None and gts_ir_aux_coef > 0.0:
            ppg_loss = ppg_loss + gts_ir_aux_coef * raw_m.gts_encoder.compute_aux_loss(
                out.ir_hidden, raw_m.static_sem, raw_m.bus_prod, raw_m.bus_cons
            )
    elif not is_v12:
        v7_aux_loss = _compute_v7_structured_aux_loss(
            out, priv_f32, belief_col_w, v_old, ret, lm, lm_denom, downside_tgt,
            val_mask=val_mask, val_denom=val_denom,
            mask_adt_entropy=mask_adt_entropy,
        )
        if v7_aux_loss is not None:
            ppg_loss = ppg_loss + v7_aux_loss
    return ppg_loss


def _compute_ppo_loss(
    model: AnyNet,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    priv: torch.Tensor,
    mask: torch.Tensor,
    act: torch.Tensor,
    tgt: torch.Tensor,
    hl_tgt: torch.Tensor,
    aux_ko_tgt: torch.Tensor,
    aux_surv_tgt: torch.Tensor,
    reg_lp: torch.Tensor | None,
    belief_col_w: torch.Tensor,
    hl_bin_centers: torch.Tensor,
    clip_coef: float,
    vf_coef: float,
    belief_coef: float,
    cur_ent_coef: float | torch.Tensor,
    lambda_kl: float | torch.Tensor,
    amp_dtype: torch.dtype | None,
    sp_only_value_loss: bool = False,
    pwin_z_weight: float = 0.50,
    base_lp: torch.Tensor | None = None,
    imex_rnad: bool = False,
    imex_h_eff: float = 0.25,
    downside_tgt: torch.Tensor | None = None,
    opp_hand: torch.Tensor | None = None,
    mc_grounded: torch.Tensor | None = None,
    in_mc_weight: float | torch.Tensor = 1.0,
    my_deck: torch.Tensor | None = None,
    use_iaac_pwin_teacher: bool = False,
    mask_adt_entropy: bool = False,
    select_ent_floor: float = 0.0,
    select_ent_target_ratio: float = 0.0,
    my_pile_bag: torch.Tensor | None = None,
    opp_played_bag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    use_amp = amp_dtype is not None and obs.is_cuda
    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    is_v9 = isinstance(raw_m, RetaimNetV9)
    is_v12 = isinstance(raw_m, RetaimNetV12)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        if is_v12:
            out = model.forward_all(
                obs,
                tok,
                eq,
                priv,
                mask,
                my_pile_bag_ids=my_pile_bag,
                opp_played_bag_ids=opp_played_bag,
            )
        elif is_v9:
            out = model.forward_all(
                obs,
                tok,
                eq,
                priv,
                mask,
                my_deck_ids=my_deck,
                opp_hand_ids=opp_hand,
                use_live_encoder=True,
                ir_slot_dropout=0.0,
                ppg_id_dropout=0.0,
                ppg_char_id_dropout=0.0,
                apply_deck_dropout=False,
            )
        elif opp_hand is not None:
            out = model.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=opp_hand)
        else:
            out = model.forward_all(obs, tok, eq, priv, mask)

    lp = out.log_probs
    old_lp = tgt[:, 0]
    v_old = tgt[:, 1]
    adv = tgt[:, 2]
    ret = tgt[:, 3]
    z_t = tgt[:, 4]
    lm = tgt[:, 5]
    sp = tgt[:, 6]
    aux_valid = tgt[:, 7]
    aux_hp_tgt = tgt[:, 8]

    new_lp = lp.gather(1, act.unsqueeze(1).long()).squeeze(1)
    log_ratio = (new_lp - old_lp) * lm
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv
    lm_denom = lm.sum().clamp_min(1.0)
    pg_loss = -(torch.minimum(surr1, surr2) * lm).sum() / lm_denom

    # 1. HL-Gauss 31-bin CE + 0.5 * oracle_win_logit BCE
    val_mask = sp if sp_only_value_loss else lm
    val_denom = val_mask.sum().clamp_min(1.0)
    win_mask = (val_mask * mc_grounded) if mc_grounded is not None else val_mask
    win_denom = win_mask.sum().clamp_min(1.0)
    v_log_probs = F.log_softmax(out.v_oracle_logits, dim=1)
    hl_ce_row = -(hl_tgt * v_log_probs).sum(dim=1)
    v_oracle_hl_loss = (hl_ce_row * val_mask).sum() / val_denom
    oracle_win_loss = (
        (F.binary_cross_entropy_with_logits(out.oracle_win_logit, z_t, reduction="none") * win_mask).sum()
        / win_denom
    ) * in_mc_weight
    v_oracle_loss = v_oracle_hl_loss + 0.5 * oracle_win_loss

    # 2. Decoupled public win head: w * exact z_t + (1 - w) * sg(sigmoid(teacher_win_logit))
    teacher_win_logit = (
        out.oracle_win_iaac_logit
        if (use_iaac_pwin_teacher and is_v9 and opp_hand is not None)
        else out.oracle_win_logit
    )
    p_win_tgt = pwin_z_weight * z_t + (1.0 - pwin_z_weight) * torch.sigmoid(teacher_win_logit.detach())
    v_pub_loss = (
        (F.binary_cross_entropy_with_logits(out.p_win_logit, p_win_tgt, reduction="none") * win_mask).sum()
        / win_denom
    ) * in_mc_weight

    # 3. KataGo EOR auxiliary losses
    aux_mask = lm * aux_valid
    aux_denom = aux_mask.sum().clamp_min(1.0)
    eor_hp_loss = (F.smooth_l1_loss(out.aux_eor_hp, aux_hp_tgt, beta=1.0, reduction="none") * aux_mask).sum() / aux_denom
    eor_surv_row = F.binary_cross_entropy_with_logits(out.aux_char_surv, aux_surv_tgt, reduction="none").mean(dim=1)
    eor_surv_loss = (eor_surv_row * aux_mask).sum() / aux_denom
    eor_ko_row = F.binary_cross_entropy_with_logits(out.aux_eor_ko, aux_ko_tgt, reduction="none").mean(dim=1)
    eor_ko_loss = (eor_ko_row * aux_mask).sum() / aux_denom
    aux_total_loss = (
        eor_hp_loss * AUX_EOR_HP_COEF
        + eor_surv_loss * AUX_EOR_SURV_COEF
        + eor_ko_loss * AUX_EOR_KO_COEF
    ) * (V9_PPO_EOR_SCALE if is_v9 else 1.0)

    # 4. Permutation-invariant 3-part Belief Head loss
    priv_f32 = priv.float()
    h_32 = F.smooth_l1_loss(out.belief_pred[:, :32], priv_f32[:, :32], beta=1.0, reduction="none")
    dice_bag_row = (h_32 * belief_col_w).sum(dim=1)
    bucket_row = F.binary_cross_entropy_with_logits(out.belief_pred[:, 32:], priv_f32[:, 32:], reduction="none").mean(dim=1)
    belief_loss = ((dice_bag_row + bucket_row) * lm).sum() / lm_denom

    # 5. Entropy + shift-invariant legal-logit z-loss
    safe_lp = torch.where(mask > 0.5, lp, torch.zeros_like(lp))
    probs = torch.exp(safe_lp) * mask
    ent_per_state = -(probs * safe_lp).sum(dim=1)
    entropy = (ent_per_state * lm).sum() / lm_denom

    n_legal = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_legal_lp = safe_lp.sum(dim=1, keepdim=True) / n_legal
    centered_lp = (safe_lp - mean_legal_lp) * mask
    z_loss_per_state = (centered_lp * centered_lp).sum(dim=1) / n_legal.squeeze(1)
    z_loss = (z_loss_per_state * lm).sum() / lm_denom

    total_loss = (
        pg_loss
        + (v_oracle_loss + v_pub_loss) * vf_coef
        + belief_loss * belief_coef
        + aux_total_loss
        + z_loss * Z_LOSS_COEF
    )
    if is_v9:
        iaac_win_loss = (
            (F.binary_cross_entropy_with_logits(out.oracle_win_iaac_logit, z_t, reduction="none") * win_mask).sum()
            / win_denom
        ) * in_mc_weight
        total_loss = total_loss + (V9_IAAC_WIN_COEF * vf_coef) * iaac_win_loss
        if out.belief_static is not None:
            bs_h32 = F.smooth_l1_loss(out.belief_static[:, :32], priv_f32[:, :32], beta=1.0, reduction="none")
            bs_row = (bs_h32 * belief_col_w).sum(dim=1) + F.binary_cross_entropy_with_logits(
                out.belief_static[:, 32:], priv_f32[:, 32:], reduction="none"
            ).mean(dim=1)
            total_loss = total_loss + V9_BELIEF_STATIC_COEF * ((bs_row * lm).sum() / lm_denom)
        if out.mode_probs is not None:
            total_loss = total_loss - V9_ADT_ENT_COEF * adt_mode_entropy(
                out.mode_probs, mask=lm if mask_adt_entropy else None
            ).mean()
    elif not is_v12:
        v7_aux_loss = _compute_v7_structured_aux_loss(
            out, priv_f32, belief_col_w, v_old, ret, lm, lm_denom, downside_tgt,
            val_mask=val_mask, val_denom=val_denom,
            mask_adt_entropy=mask_adt_entropy,
        )
        if v7_aux_loss is not None:
            total_loss = total_loss + v7_aux_loss

    # 6. Regularization: either A-stable IMEX Forward-KL (Tier B3, handles both R-NaD & PFSP MaxEnt)
    #    or standard explicit MaxEnt + Rao-Blackwellized R-NaD KL.
    if imex_rnad and base_lp is not None:
        imex_loss = imex_rnad_forward_kl_loss(
            lp,
            base_lp,
            reg_lp,
            mask,
            lm,
            sp,
            lambda_kl,
            cur_ent_coef,
            h_eff=imex_h_eff,
        )
        total_loss = total_loss + imex_loss
        if reg_lp is not None:
            kl_per_state = (probs * (safe_lp - reg_lp.float())).sum(dim=1)
            sp_denom = sp.sum().clamp_min(1.0)
            rnad_kl = (kl_per_state * sp).sum() / sp_denom
        else:
            rnad_kl = torch.zeros((), device=lp.device, dtype=torch.float32)
    else:
        total_loss = total_loss - entropy * cur_ent_coef
        if reg_lp is not None:
            kl_per_state = (probs * (safe_lp - reg_lp.float())).sum(dim=1)
            sp_denom = sp.sum().clamp_min(1.0)
            rnad_kl = (kl_per_state * sp).sum() / sp_denom
            total_loss = total_loss + rnad_kl * lambda_kl
        else:
            rnad_kl = torch.zeros((), device=lp.device, dtype=torch.float32)

    if select_ent_floor > 0.0:
        total_loss = total_loss + select_card_entropy_floor_loss(
            lp,
            mask,
            select_ent_floor,
            target_ent_ratio=select_ent_target_ratio,
        )

    # Detached metrics vector (14 scalars, zero mid-loop sync)
    with torch.no_grad():
        dec_mask = lm * ((mask > 0.5).sum(dim=1) >= 6).float()
        dec_denom = dec_mask.sum().clamp_min(1.0)
        ent_dec = (ent_per_state * dec_mask).sum() / dec_denom

        akl = (((ratio - 1.0) - log_ratio) * lm).sum() / lm_denom
        mean_abs_lr = (log_ratio.abs() * lm).sum() / lm_denom
        clipped = ((ratio - 1.0).abs() > clip_coef).float()
        clip_frac = (clipped * lm).sum() / lm_denom

        ret_mean = (ret * val_mask).sum() / val_denom
        ret_var = (((ret - ret_mean) ** 2) * val_mask).sum().div(val_denom).clamp_min(1e-6)
        v_oracle = (F.softmax(out.v_oracle_logits.detach(), dim=1) * hl_bin_centers).sum(dim=1)
        v_pub = torch.sigmoid(out.p_win_logit.detach()) * 2.0 - 1.0
        vo_err = v_oracle - ret
        vo_err_mean = (vo_err * val_mask).sum() / val_denom
        vo_ev = (1.0 - (((vo_err - vo_err_mean) ** 2) * val_mask).sum() / val_denom / ret_var).clamp(-5.0, 1.0)
        vp_err = v_pub - ret
        vp_err_mean = (vp_err * val_mask).sum() / val_denom
        vp_ev = (1.0 - (((vp_err - vp_err_mean) ** 2) * val_mask).sum() / val_denom / ret_var).clamp(-5.0, 1.0)

        metrics = torch.stack(
            (
                total_loss.detach(),
                pg_loss.detach(),
                v_oracle_loss.detach(),
                v_pub_loss.detach(),
                belief_loss.detach(),
                aux_total_loss.detach(),
                entropy.detach(),
                akl,
                clip_frac,
                rnad_kl.detach(),
                vo_ev,
                vp_ev,
                ent_dec,
                mean_abs_lr,
            )
        )
    return total_loss, metrics


def _maybe_compile(fn, compile_mode: str, device: torch.device):
    if compile_mode == "none" or device.type != "cuda":
        return fn
    return torch.compile(fn, mode=compile_mode, fullgraph=False)


def compact_lm_indices(lm_col: torch.Tensor, mb: int) -> torch.Tensor | None:
    """Return static-shape `[K * mb]` index tensor covering all `lm > 0.5` rows (padded with `lm == 0`).

    Returns `None` if compaction saves fewer than one full minibatch (e.g. pure self-play).
    Because padded tail rows have `lm == 0.0`, PPO/value/belief/aux losses and gradients are
    100% mathematically identical to full-batch iteration while skipping wasted opponent FLOPs.
    """
    total = int(lm_col.numel())
    if mb <= 0 or total <= mb:
        return None
    valid = torch.nonzero(lm_col > 0.5, as_tuple=False).squeeze(-1)
    n_valid = int(valid.numel())
    if n_valid == 0:
        return None
    n_padded = ((n_valid + mb - 1) // mb) * mb
    if n_padded >= total:
        return None
    pad_needed = n_padded - n_valid
    if pad_needed == 0:
        return valid
    dead = torch.nonzero(lm_col <= 0.5, as_tuple=False).squeeze(-1)
    if int(dead.numel()) < pad_needed:
        return None
    return torch.cat((valid, dead[:pad_needed]), dim=0)


def _atomic_symlink(link_path: Path, rel_target: str) -> None:
    tmp_lnk = link_path.with_name(link_path.name + ".tmp_lnk")
    if tmp_lnk.exists() or tmp_lnk.is_symlink():
        tmp_lnk.unlink()
    os.symlink(rel_target, tmp_lnk)
    os.replace(tmp_lnk, link_path)


def _resolve_resume_stem(raw_stem: str) -> tuple[str, str]:
    gen_root = Path(f"{raw_stem}_gen")
    latest_p = gen_root / "LATEST.json"
    if latest_p.exists():
        info = json.loads(latest_p.read_text(encoding="utf-8"))
        gen_name = str(info["gen_dir"])
        return str(gen_root / gen_name / "ckpt"), raw_stem
    return raw_stem, raw_stem


def _save_full_checkpoint(
    model: AnyNet,
    ema_params: list[torch.Tensor] | None,
    reg_net: AnyNet,
    reg_ema_params: list[torch.Tensor] | None,
    optimizers: list[torch.optim.Optimizer],
    pfsp_pool: StratifiedPfspPool,
    cfg: TrainConfig,
    net_cfg: AnyNetCfg,
    updates_done: int,
    global_steps: int,
    ema_adv_std: float,
    *,
    raw_decks_spec: str | None = None,
    git_sha: str | None = None,
    health_gate: HealthGateState | None = None,
    save_stem_override: str | None = None,
) -> None:
    stem = ckpt_stem(save_stem_override if save_stem_override is not None else cfg.save_path)
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    use_gen = save_stem_override is None
    gen_name = f"u{updates_done:06d}"
    gen_root = Path(f"{stem}_gen")
    if use_gen:
        gen_dir = gen_root / gen_name
        gen_dir.mkdir(parents=True, exist_ok=True)
        write_stem = str(gen_dir / "ckpt")
    else:
        gen_dir = Path(stem).parent
        write_stem = stem
    save_p = Path(f"{write_stem}.safetensors")
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    if isinstance(raw_model, RetaimNetV9) and isinstance(net_cfg, RetaimNetV9Config):
        raw_model.refresh_baked_gts_sem_()
        sidecar_p = Path(f"{write_stem}.gts_encoder.safetensors") if raw_model.gts_encoder is not None else None
        export_safetensors_v9(
            raw_model,
            save_p,
            net_cfg,
            dtype=torch.float32,
            bake_serving=True,
            sidecar_path=sidecar_p,
        )
        export_safetensors_v9(
            raw_model,
            Path(f"{write_stem}.train_weights.safetensors"),
            net_cfg,
            dtype=torch.float32,
            bake_serving=False,
        )
        if ema_params is not None:
            ema_sidecar = (
                Path(f"{write_stem}.ema.gts_encoder.safetensors") if raw_model.gts_encoder is not None else None
            )
            _export_v9_ema_serving(
                raw_model,
                ema_params,
                Path(f"{write_stem}.ema.safetensors"),
                net_cfg,
                sidecar_path=ema_sidecar,
            )
    else:
        _export_ckpt(raw_model.state_dict(), save_p, net_cfg, dtype=torch.float32)

        if cfg.use_critic_opp_hand:
            from safetensors.torch import save_file as _st_save_aux

            aux_critic = {
                k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
                for k, v in raw_model.state_dict().items()
                if k.startswith("critic_opp_hand_")
            }
            if aux_critic:
                aux_p = Path(f"{write_stem}.aux_critic.safetensors")
                aux_tmp = Path(f"{write_stem}.aux_critic.safetensors.tmp")
                _st_save_aux(aux_critic, str(aux_tmp))
                os.replace(aux_tmp, aux_p)

        if ema_params is not None:
            ema_sd = {
                name: ema_p
                for (name, _), ema_p in zip(raw_model.named_parameters(), ema_params)
            }
            _export_ckpt(ema_sd, f"{write_stem}.ema.safetensors", net_cfg, dtype=torch.float32)

    opt_classes = [type(o).__name__ for o in optimizers]
    eff_decks_spec = raw_decks_spec if raw_decks_spec is not None else (cfg.decks_path or "v7.3")
    eff_git_sha = git_sha if git_sha is not None else _get_git_sha()

    pfsp_state = pfsp_pool.save_to_dir(stem, net_cfg)
    raw_reg = reg_net._orig_mod if hasattr(reg_net, "_orig_mod") else reg_net
    extra_opt_tensors: dict[str, torch.Tensor] = {
        f"reg.{k}": v.detach().cpu() for k, v in raw_reg.state_dict().items()
    }
    if reg_ema_params is not None:
        for pi, p in enumerate(reg_ema_params):
            extra_opt_tensors[f"reg_ema.{pi}"] = p.detach().cpu()
    if ema_params is not None:
        for pi, p in enumerate(ema_params):
            extra_opt_tensors[f"ema.{pi}"] = p.detach().cpu()
    save_optimizer_safetensors(Path(f"{write_stem}.opt.safetensors"), optimizers, extra_tensors=extra_opt_tensors)

    pfsp_meta = pfsp_pool.meta()
    arch_name = _arch_name_for_cfg(net_cfg)
    arch_cfg: dict[str, Any] = {
        "vocab_size": native.VOCAB_SIZE,
        "vocab_hash": native.VOCAB_HASH_HEX,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "use_relu_sq": cfg.use_relu_sq,
        "ffn_mult": cfg.ffn_mult,
        "actor_h3_blocks": cfg.actor_h3_blocks,
        "critic_h3_blocks": cfg.critic_h3_blocks,
        "id_dropout": cfg.id_dropout,
    }
    if isinstance(net_cfg, RetaimNetV12Config):
        arch_cfg.update(
            {
                "schema_version": net_cfg.schema_version,
                "privileged_dim": net_cfg.privileged_dim,
                "use_full_bus128": net_cfg.use_full_bus128,
                "bus_channels": net_cfg.bus_channels,
                "id_soft_cap_radius": net_cfg.id_soft_cap_radius,
                "use_peri_ln": net_cfg.use_peri_ln,
                "use_factored_mulligan": net_cfg.use_factored_mulligan,
            }
        )
    elif isinstance(net_cfg, RetaimNetV9Config):
        arch_cfg.update(
            {
                "use_gts_ir_net": net_cfg.use_gts_ir_net,
                "use_block_attnres": net_cfg.use_block_attnres,
                "attnres_groups": net_cfg.attnres_groups,
                "use_full_bus96": net_cfg.use_full_bus96,
                "use_r0_deck_compiler": net_cfg.use_r0_deck_compiler,
                "use_adt_modes": net_cfg.use_adt_modes,
                "use_sheaf_equip": net_cfg.use_sheaf_equip,
                "use_simple_deck_pool": net_cfg.use_simple_deck_pool,
                "use_isotropic_96": net_cfg.use_isotropic_96,
                "use_peri_ln": net_cfg.use_peri_ln,
                "deck_dropout": net_cfg.deck_dropout,
                "id_soft_cap_radius": net_cfg.id_soft_cap_radius,
                "bus_channels": net_cfg.bus_channels,
                "r0_d_model": net_cfg.r0_d_model,
                "r0_n_heads": net_cfg.r0_n_heads,
                "r0_n_layers": net_cfg.r0_n_layers,
                "adt_num_modes": net_cfg.adt_num_modes,
                "schema_version": net_cfg.schema_version,
                "privileged_dim": net_cfg.privileged_dim,
                "use_v10_bus_tables": net_cfg.use_v10_bus_tables,
            }
        )
    elif isinstance(net_cfg, RetaimNetV7Config):
        arch_cfg.update(
            {
                "use_sheaf_bus": net_cfg.use_sheaf_bus,
                "use_r0_hypernet": net_cfg.use_r0_hypernet,
                "use_sheaf_sdpa": net_cfg.use_sheaf_sdpa,
                "use_mini_evoformer": net_cfg.use_mini_evoformer,
                "use_adt_modes": net_cfg.use_adt_modes,
                "use_structured_heads": net_cfg.use_structured_heads,
                "bus_channels": net_cfg.bus_channels,
                "r0_d_model": net_cfg.r0_d_model,
                "r0_n_heads": net_cfg.r0_n_heads,
                "r0_n_layers": net_cfg.r0_n_layers,
                "pair_dim": net_cfg.pair_dim,
                "adt_num_modes": net_cfg.adt_num_modes,
            }
        )
    state_json = {
        "arch": arch_name,
        "vocab_hash": native.VOCAB_HASH_HEX,
        "framework": "pytorch",
        "git_sha": eff_git_sha,
        "decks_spec": eff_decks_spec,
        "optimizer_classes": opt_classes,
        "update": updates_done,
        "global_steps": global_steps,
        "ema_adv_std": ema_adv_std,
        "pfsp_meta": pfsp_meta,
        "pfsp_pool": pfsp_state,
        "arch_cfg": arch_cfg,
    }
    if health_gate is not None:
        state_json["health_gate"] = {
            "markout_consec_fails": health_gate.markout_consec_fails,
            "r3p_brier_consec_fails": health_gate.r3p_brier_consec_fails,
            "pg_losses_window": [float(x) for x in health_gate.pg_losses_window],
            "pg_window_checked": bool(health_gate.pg_window_checked),
            "trunk_rms_base": health_gate.trunk_rms_base,
        }
    write_json_atomic(Path(f"{write_stem}.state.json"), state_json)
    commit, gi_ver = native.upstream_info()
    meta_json: dict[str, Any] = {
        "arch": arch_name,
        "vocab_hash": native.VOCAB_HASH_HEX,
        "upstream_commit": commit,
        "gi_version": gi_ver,
        "framework": "pytorch",
        "optimizer": cfg.optimizer,
        "updates": updates_done,
        "global_steps": global_steps,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "use_relu_sq": cfg.use_relu_sq,
        "ffn_mult": cfg.ffn_mult,
        "actor_h3_blocks": cfg.actor_h3_blocks,
        "critic_h3_blocks": cfg.critic_h3_blocks,
        "id_dropout": cfg.id_dropout,
        "ema_decay": cfg.ema_decay,
        "exploiter_ratio": cfg.exploiter_ratio,
        "exploiter_active": bool(cfg.exploiter_ratio > 0.0 and cfg.pfsp_pool_size > 0),
        "rnad_eta": cfg.rnad_eta,
        "rnad_eta_end": cfg.rnad_eta_end,
        "ent_coef_end": cfg.ent_coef_end,
        "lr_schedule": cfg.lr_schedule,
        "sp_only_value_loss": cfg.sp_only_value_loss,
        "pwin_z_weight": cfg.pwin_z_weight,
        "reg_ema_tau": cfg.reg_ema_tau,
        "use_critic_opp_hand": cfg.use_critic_opp_hand,
        "deferred_mc_value": cfg.deferred_mc_value,
    }
    if isinstance(net_cfg, RetaimNetV12Config):
        meta_json.update(
            {
                "schema_version": net_cfg.schema_version,
                "privileged_dim": net_cfg.privileged_dim,
                "use_full_bus128": net_cfg.use_full_bus128,
                "use_peri_ln": net_cfg.use_peri_ln,
                "use_factored_mulligan": net_cfg.use_factored_mulligan,
                "id_soft_cap_radius": net_cfg.id_soft_cap_radius,
                "id_emb_wd": cfg.id_emb_wd,
                "v9_curriculum": cfg.v9_curriculum,
                "v9_slice_probs": list(cfg.v9_slice_probs),
                "v9_sharp_mirror_prob": cfg.v9_sharp_mirror_prob,
            }
        )
    elif isinstance(net_cfg, RetaimNetV9Config):
        meta_json.update(
            {
                "use_gts_ir_net": net_cfg.use_gts_ir_net,
                "use_block_attnres": net_cfg.use_block_attnres,
                "attnres_groups": net_cfg.attnres_groups,
                "use_full_bus96": net_cfg.use_full_bus96,
                "use_r0_deck_compiler": net_cfg.use_r0_deck_compiler,
                "use_adt_modes": net_cfg.use_adt_modes,
                "use_sheaf_equip": net_cfg.use_sheaf_equip,
                "use_simple_deck_pool": net_cfg.use_simple_deck_pool,
                "use_isotropic_96": net_cfg.use_isotropic_96,
                "use_peri_ln": net_cfg.use_peri_ln,
                "deck_dropout": net_cfg.deck_dropout,
                "id_soft_cap_radius": net_cfg.id_soft_cap_radius,
                "id_emb_wd": cfg.id_emb_wd,
                "gts_encoder_lr_scale": cfg.gts_encoder_lr_scale,
                "gts_encoder_grad_clip": cfg.gts_encoder_grad_clip,
                "v9_curriculum": cfg.v9_curriculum,
                "v9_slice_probs": list(cfg.v9_slice_probs),
                "v9_sharp_mirror_prob": cfg.v9_sharp_mirror_prob,
                "lethal_mine_cap": cfg.lethal_mine_cap,
                "nrs_aux_coef": cfg.nrs_aux_coef,
                "r0_aux_coef": cfg.r0_aux_coef if net_cfg.use_r0_deck_compiler else 0.0,
                "gts_ir_aux_coef": cfg.gts_ir_aux_coef,
                "schema_version": net_cfg.schema_version,
                "privileged_dim": net_cfg.privileged_dim,
                "use_v10_bus_tables": net_cfg.use_v10_bus_tables,
            }
        )
    elif isinstance(net_cfg, RetaimNetV7Config):
        meta_json.update(
            {
                "use_sheaf_bus": net_cfg.use_sheaf_bus,
                "use_r0_hypernet": net_cfg.use_r0_hypernet,
                "use_sheaf_sdpa": net_cfg.use_sheaf_sdpa,
                "use_mini_evoformer": net_cfg.use_mini_evoformer,
                "use_adt_modes": net_cfg.use_adt_modes,
                "use_structured_heads": net_cfg.use_structured_heads,
                "bus_channels": net_cfg.bus_channels,
                "r0_d_model": net_cfg.r0_d_model,
                "r0_n_heads": net_cfg.r0_n_heads,
                "r0_n_layers": net_cfg.r0_n_layers,
                "pair_dim": net_cfg.pair_dim,
                "adt_num_modes": net_cfg.adt_num_modes,
            }
        )
    write_json_atomic(Path(f"{write_stem}.meta.json"), meta_json)
    if use_gen:
        write_json_atomic(
            gen_root / "LATEST.json",
            {
                "gen_dir": gen_name,
                "update": updates_done,
                "global_steps": global_steps,
            },
        )
        base_name = Path(stem).name
        for ext in (
            "safetensors",
            "train_weights.safetensors",
            "ema.safetensors",
            "gts_encoder.safetensors",
            "ema.gts_encoder.safetensors",
            "aux_critic.safetensors",
            "opt.safetensors",
            "state.json",
            "meta.json",
        ):
            src_f = gen_dir / f"ckpt.{ext}"
            if src_f.exists():
                _atomic_symlink(Path(f"{stem}.{ext}"), f"{base_name}_gen/{gen_name}/ckpt.{ext}")
        other_dirs = sorted(
            (
                p
                for p in gen_root.iterdir()
                if p.is_dir() and p.name.startswith("u") and p != gen_dir
            ),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        for old_dir in other_dirs[:-1]:
            shutil.rmtree(old_dir, ignore_errors=True)


def _mine_lethal_into_buffers(
    env: Any,
    lm_cap: int,
    lm_obs: torch.Tensor,
    lm_tok: torch.Tensor,
    lm_eq: torch.Tensor,
    lm_mask: torch.Tensor,
    lm_tgt: torch.Tensor,
    lm_md: torch.Tensor,
) -> dict[str, int]:
    return env.mine_lethal_into_ptrs(
        lm_cap,
        lm_obs.data_ptr(),
        lm_tok.data_ptr(),
        lm_eq.data_ptr(),
        lm_mask.data_ptr(),
        lm_tgt.data_ptr(),
        lm_md.data_ptr(),
        9,
        512,
        2,
    )


def run_training(cfg: TrainConfig) -> None:
    validate_train_cfg(cfg)
    if cfg.champ_ckpt_path is not None:
        chk_net, chk_arch = load_eval_net(
            cfg.champ_ckpt_path, torch.device("cpu"), attn_backend=cfg.attn_backend
        )
        del chk_net
        print(
            f"[Retaim-PT] Pre-validated --champ-ckpt ({chk_arch}): {cfg.champ_ckpt_path}"
        )
    if apply_init_from_defaults(cfg):
        print(
            "[Retaim-PT] --init-from active without explicit --hp-shaping: forcing hp_shaping=0.0"
        )
    git_sha = _get_git_sha()
    raw_decks_spec = cfg.decks_path or "v7.3"
    if cfg.blend_decks_path is not None:
        raw_decks_spec = f"{raw_decks_spec}@{1.0 - cfg.blend_ratio:.4f}+{cfg.blend_decks_path}@{cfg.blend_ratio:.4f}"

    torch.manual_seed(cfg.seed)
    py_rng = random.Random(cfg.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    amp_dtype = resolve_amp_dtype(cfg.precision, device)
    is_bf16_buf = amp_dtype == torch.bfloat16
    use_cuda = device.type == "cuda"
    use_ping_pong = use_cuda and cfg.num_envs >= 2 and (cfg.num_envs % 2 == 0)

    net_cfg = _build_net_cfg(cfg)
    if use_cuda:
        _verify_attention_backward_any(net_cfg, device, amp_dtype)

    model = _build_net(net_cfg).to(device)
    infer_net = _build_net(net_cfg).to(device).eval()
    reg_net = _build_net(net_cfg).to(device).eval()
    frozen_opp_active = cfg.frozen_opp_path is not None
    if frozen_opp_active:
        assert cfg.frozen_opp_path is not None
        opp_net, frozen_opp_arch = load_eval_net(
            cfg.frozen_opp_path, device, attn_backend=cfg.attn_backend
        )
        opp_sv = int(getattr(getattr(opp_net, "cfg", None), "schema_version", 9))
        if opp_sv != cfg.schema_version:
            raise ValueError(
                f"--frozen-opp schema_version={opp_sv} != training schema_version={cfg.schema_version}"
            )
        print(
            f"[Retaim-PT] Loaded frozen opponent {cfg.frozen_opp_path} "
            f"(arch={frozen_opp_arch}, ratio={cfg.frozen_opp_ratio:.2f})"
        )
    else:
        # `opp_net` only ever runs `forward_policy`, and PFSP snapshots strip train-only heads.
        if isinstance(net_cfg, RetaimNetV9Config):
            opp_net_cfg: AnyNetCfg = replace(
                net_cfg,
                use_critic_opp_hand=False,
                use_gts_ir_net=False,
            )
        else:
            opp_net_cfg = (
                replace(net_cfg, use_critic_opp_hand=False)
                if getattr(net_cfg, "use_critic_opp_hand", False)
                else net_cfg
            )
        opp_net = _build_net(opp_net_cfg).to(device).eval()
    for p in infer_net.parameters():
        p.requires_grad_(False)
    for p in reg_net.parameters():
        p.requires_grad_(False)
    for p in opp_net.parameters():
        p.requires_grad_(False)

    # Keep shadow nets (`infer_net`, `reg_net`, `opp_net`) in FP32 and run them under `autocast(amp_dtype)`
    # so `rms_norm`, biases, and residual streams match `model` (FP32 master + AMP) bit-for-bit.
    # Pure BF16 shadow weights caused `mean=0.032, max=0.298` rollout-vs-train PPO IS drift!
    use_infer_amp = use_cuda and amp_dtype is not None

    maybe_enable_fp8_(model, cfg, device)
    optimizers, trunk_2d = build_optimizers(model, cfg, device)
    use_rnad = cfg.rnad_eta > 0.0 or (cfg.rnad_eta_end is not None and cfg.rnad_eta_end > 0.0)
    ema_params: list[torch.Tensor] | None = (
        [p.detach().float().clone() for p in model.parameters()]
        if cfg.ema_decay > 0.0
        else None
    )
    # FP32 `reg_net` updates in-place via `lerp_` without a separate EMA shadow copy.
    reg_ema_params: list[torch.Tensor] | None = None

    pfsp_pool = StratifiedPfspPool(
        max_total=cfg.pfsp_pool_size,
        snap_dtype=torch.float32 if cfg.pfsp_fp32_snapshots else (amp_dtype if amp_dtype is not None else torch.float32),
    )
    start_update = 0
    global_steps = 0
    ema_adv_std = 0.5
    restored_markout_consec_fails = 0
    restored_r3p_brier_consec_fails = 0
    restored_trunk_rms_base: float | None = None
    restored_pg_losses_window: list[float] = []
    restored_pg_window_checked = False

    cur_opt_classes = [type(o).__name__ for o in optimizers]
    if cfg.init_from_path is not None:
        init_path = Path(cfg.init_from_path)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-from checkpoint not found: {init_path}")
        if isinstance(model, RetaimNetV9) and isinstance(net_cfg, RetaimNetV9Config):
            init_stem = ckpt_stem(str(init_path))
            tw_sibling = Path(f"{init_stem}.train_weights.safetensors")
            load_path = (
                tw_sibling
                if (init_path.name != tw_sibling.name and tw_sibling.exists())
                else init_path
            )
            sd_v9, meta_v9 = load_and_verify_safetensors_v9(load_path, net_cfg, device=device)
            incompatible = model.load_state_dict(sd_v9, strict=False)
            bad_missing = [
                k
                for k in incompatible.missing_keys
                if not any(k.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES)
            ]
            if bad_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"--init-from v9 mismatch: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
                )
            if any(k.startswith("critic_win_iaac.") for k in incompatible.missing_keys):
                with torch.no_grad():
                    model.critic_win_iaac.weight.copy_(model.critic_win.weight)
                    model.critic_win_iaac.bias.copy_(model.critic_win.bias)
            loaded_gts_enc = any(k.startswith("gts_encoder.") for k in sd_v9)
            if not loaded_gts_enc and model.gts_encoder is not None:
                enc_sidecar = Path(f"{init_stem}.gts_encoder.safetensors")
                if enc_sidecar.exists():
                    enc_loaded, _row_hashes, _enc_meta = load_gts_encoder_sidecar(
                        enc_sidecar, device=device
                    )
                    model.gts_encoder.load_state_dict(enc_loaded.state_dict(), strict=True)
                    loaded_gts_enc = True
            if meta_v9.get("id_emb_baked") == "true" and net_cfg.id_soft_cap_radius > 0.0:
                with torch.no_grad():
                    model.id_emb.weight.copy_(
                        invert_radial_soft_cap(model.id_emb.weight, net_cfg.id_soft_cap_radius)
                    )
            model._id_emb_baked = False
            if loaded_gts_enc:
                model.refresh_baked_gts_sem_()
            elif model.gts_encoder is not None:
                raise RuntimeError(
                    f"--init-from v9 serving checkpoint {init_path} has no sibling "
                    f"{tw_sibling} or {init_stem}.gts_encoder.safetensors; "
                    f"refusing to overwrite baked gts_sem with random GtsIrNet weights."
                )
        else:
            sd = _load_and_verify_ckpt(init_path, net_cfg, device=device)
            if cfg.use_critic_opp_hand:
                incompatible = model.load_state_dict(sd, strict=False)
                bad_missing = [k for k in incompatible.missing_keys if not k.startswith("critic_opp_hand_")]
                if bad_missing or incompatible.unexpected_keys:
                    raise RuntimeError(
                        f"--init-from mismatch: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
                    )
            else:
                model.load_state_dict(sd, strict=True)
        copy_state_into_net_(reg_net, {n: p.detach() for n, p in model.named_parameters()})
        if reg_ema_params is not None:
            for dst, src in zip(reg_ema_params, reg_net.parameters()):
                dst.copy_(src.detach().float())
        if ema_params is not None:
            for dst, src in zip(ema_params, model.parameters()):
                dst.copy_(src.detach().float())
        if cfg.keep_pfsp_from is not None:
            pfsp_stem = ckpt_stem(cfg.keep_pfsp_from)
            pfsp_state_p = Path(f"{pfsp_stem}.state.json")
            if not pfsp_state_p.exists():
                raise FileNotFoundError(f"--keep-pfsp-from state.json not found: {pfsp_state_p}")
            pfsp_st = json.loads(pfsp_state_p.read_text(encoding="utf-8"))
            loaded_n = pfsp_pool.load_from_state(pfsp_stem, pfsp_st.get("pfsp_pool", {}), net_cfg)
            print(f"[Retaim-PT] Loaded {loaded_n} PFSP snapshots from {pfsp_stem} (--keep-pfsp-from)")
        print(
            f"[Retaim-PT] Initialized weights from {init_path} "
            f"(fresh upd=0, fresh optimizers={cur_opt_classes}, hp_shaping={cfg.hp_shaping})"
        )
    elif cfg.resume_path is not None:
        stem, pfsp_root_stem = _resolve_resume_stem(ckpt_stem(cfg.resume_path))
        if isinstance(model, RetaimNetV9) and isinstance(net_cfg, RetaimNetV9Config):
            tw_path = Path(f"{stem}.train_weights.safetensors")
            if not tw_path.exists():
                raise FileNotFoundError(
                    f"v9 --resume requires unbaked training weights at {tw_path}"
                )
            sd_v9, _meta_v9 = load_and_verify_safetensors_v9(tw_path, net_cfg, device=device)
            model.load_state_dict(sd_v9, strict=True)
            model._id_emb_baked = False
            model.refresh_baked_gts_sem_()
        else:
            st_path = Path(f"{stem}.safetensors")
            sd = _load_and_verify_ckpt(st_path, net_cfg, device=device)
            if cfg.use_critic_opp_hand:
                aux_p = Path(f"{stem}.aux_critic.safetensors")
                if aux_p.exists():
                    from safetensors import safe_open as _so_aux

                    with _so_aux(str(aux_p), framework="pt", device=str(device)) as af:
                        for ak in af.keys():  # noqa: SIM118
                            sd[ak] = af.get_tensor(ak)
                    model.load_state_dict(sd, strict=True)
                else:
                    incompatible = model.load_state_dict(sd, strict=False)
                    bad_missing = [k for k in incompatible.missing_keys if not k.startswith("critic_opp_hand_")]
                    if bad_missing or incompatible.unexpected_keys:
                        raise RuntimeError(
                            f"--resume mismatch: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
                        )
            else:
                model.load_state_dict(sd, strict=True)
        state_p = Path(f"{stem}.state.json")
        if state_p.exists():
            st = json.loads(state_p.read_text(encoding="utf-8"))
            for warn_key in ("git_sha", "decks_spec", "optimizer_classes"):
                if warn_key not in st:
                    print(f"[warn] Legacy resume checkpoint {state_p} missing `{warn_key}`")
            ckpt_decks = st.get("decks_spec")
            if ckpt_decks is not None and ckpt_decks != raw_decks_spec:
                print(
                    f"[warn] Resume decks_spec changed: checkpoint={ckpt_decks!r} current={raw_decks_spec!r}"
                )
            ckpt_opt_classes = st.get("optimizer_classes")
            if ckpt_opt_classes is not None and list(ckpt_opt_classes) != cur_opt_classes:
                raise ValueError(
                    f"Resume optimizer_classes mismatch in {state_p}: "
                    f"checkpoint={list(ckpt_opt_classes)} current={cur_opt_classes}"
                )
            start_update = int(st.get("update", 0))
            global_steps = int(st.get("global_steps", 0))
            ema_adv_std = float(st.get("ema_adv_std", 0.5))
            hg_st = st.get("health_gate")
            if isinstance(hg_st, dict):
                restored_markout_consec_fails = int(hg_st.get("markout_consec_fails", 0))
                restored_r3p_brier_consec_fails = int(hg_st.get("r3p_brier_consec_fails", 0))
                raw_pg_win = hg_st.get("pg_losses_window")
                if isinstance(raw_pg_win, list):
                    restored_pg_losses_window = [float(x) for x in raw_pg_win]
                restored_pg_window_checked = bool(hg_st.get("pg_window_checked", False))
                raw_tr_base = hg_st.get("trunk_rms_base")
                if raw_tr_base is not None:
                    tr_base_val = float(raw_tr_base)
                    if math.isfinite(tr_base_val) and tr_base_val > 0.0:
                        restored_trunk_rms_base = tr_base_val
            if "pfsp_pool" in st:
                pfsp_pool.load_from_state(pfsp_root_stem, st["pfsp_pool"], net_cfg)
        opt_st_path = Path(f"{stem}.opt.safetensors")
        train_pt = Path(f"{stem}.train.pt")
        ema_restored = False
        reg_ema_restored = False
        if opt_st_path.exists():
            orig_opt_meta = [
                (
                    [pg.get("weight_decay", 0.0) != 0.0 for pg in opt.param_groups],
                    [bool(pg.get("is_id_emb", False)) for pg in opt.param_groups],
                    ["momentum" in pg for pg in opt.param_groups],
                )
                for opt in optimizers
            ]
            extras = load_optimizer_safetensors(opt_st_path, optimizers)
            for opt, (orig_has_wd, orig_is_id_emb, orig_has_mom) in zip(optimizers, orig_opt_meta):
                for pg, has_wd, is_id_emb, has_mom in zip(
                    opt.param_groups, orig_has_wd, orig_is_id_emb, orig_has_mom
                ):
                    if is_id_emb:
                        if cfg.explicit_id_emb_wd:
                            loaded_wd = float(pg.get("weight_decay", 0.0))
                            if not math.isclose(loaded_wd, cfg.id_emb_wd, rel_tol=1e-6, abs_tol=1e-12):
                                if not cfg.allow_resume_override:
                                    raise ValueError(
                                        f"Refusing to silently override {type(opt).__name__} id_emb weight_decay on --resume "
                                        f"(loaded={loaded_wd}, cli={cfg.id_emb_wd}). Pass --allow-resume-override."
                                    )
                                pg["weight_decay"] = cfg.id_emb_wd
                    elif cfg.explicit_weight_decay and has_wd:
                        loaded_wd = float(pg.get("weight_decay", 0.0))
                        if not math.isclose(loaded_wd, cfg.weight_decay, rel_tol=1e-6, abs_tol=1e-12):
                            if not cfg.allow_resume_override:
                                raise ValueError(
                                    f"Refusing to silently override {type(opt).__name__} weight_decay on --resume "
                                    f"(loaded={loaded_wd}, cli={cfg.weight_decay}). Pass --allow-resume-override."
                                )
                            pg["weight_decay"] = cfg.weight_decay
                    if cfg.explicit_muon_momentum and has_mom:
                        loaded_mom = float(pg["momentum"])
                        if not math.isclose(loaded_mom, cfg.muon_momentum, rel_tol=1e-6, abs_tol=1e-12):
                            if not cfg.allow_resume_override:
                                raise ValueError(
                                    f"Refusing to silently override {type(opt).__name__} momentum on --resume "
                                    f"(loaded={loaded_mom}, cli={cfg.muon_momentum}). Pass --allow-resume-override."
                                )
                            pg["momentum"] = cfg.muon_momentum
            reg_sd = {k[4:]: v.to(device=device) for k, v in extras.items() if k.startswith("reg.")}
            if reg_sd:
                reg_net.load_state_dict(reg_sd, strict=True)
            if reg_ema_params is not None and "reg_ema.0" in extras:
                for pi, dst in enumerate(reg_ema_params):
                    dst.copy_(extras[f"reg_ema.{pi}"].to(device=device, dtype=torch.float32))
                reg_ema_restored = True
            if ema_params is not None and "ema.0" in extras:
                for pi, dst in enumerate(ema_params):
                    dst.copy_(extras[f"ema.{pi}"].to(device=device, dtype=torch.float32))
                ema_restored = True
            print(f"[Retaim-PT] Restored zero-pickle optimizer state from {opt_st_path}")
        elif train_pt.exists():
            ck = torch.load(train_pt, map_location=device, weights_only=False)
            pt_opt_classes = ck.get("optimizer_classes")
            if pt_opt_classes is None:
                print(f"[warn] Legacy resume checkpoint {train_pt} missing `optimizer_classes`")
            elif list(pt_opt_classes) != cur_opt_classes:
                raise ValueError(
                    f"Resume optimizer_classes mismatch in {train_pt}: "
                    f"checkpoint={list(pt_opt_classes)} current={cur_opt_classes}"
                )
            saved_opts = ck["optimizers"]
            if len(saved_opts) != len(optimizers):
                raise ValueError(
                    f"Resume optimizer count mismatch in {train_pt}: "
                    f"checkpoint={len(saved_opts)} current={len(optimizers)}"
                )
            for opt, osd in zip(optimizers, saved_opts):
                orig_has_wd = [pg.get("weight_decay", 0.0) != 0.0 for pg in opt.param_groups]
                orig_is_id_emb = [bool(pg.get("is_id_emb", False)) for pg in opt.param_groups]
                orig_has_mom = ["momentum" in pg for pg in opt.param_groups]
                opt.load_state_dict(osd)
                for pg, has_wd, is_id_emb, has_mom in zip(
                    opt.param_groups, orig_has_wd, orig_is_id_emb, orig_has_mom
                ):
                    if is_id_emb:
                        if cfg.explicit_id_emb_wd:
                            loaded_wd = float(pg.get("weight_decay", 0.0))
                            if not math.isclose(loaded_wd, cfg.id_emb_wd, rel_tol=1e-6, abs_tol=1e-12):
                                if not cfg.allow_resume_override:
                                    raise ValueError(
                                        f"Refusing to silently override {type(opt).__name__} id_emb weight_decay on --resume "
                                        f"(loaded={loaded_wd}, cli={cfg.id_emb_wd}). Pass --allow-resume-override."
                                    )
                                pg["weight_decay"] = cfg.id_emb_wd
                                print(
                                    f"[Retaim-PT] --allow-resume-override: {type(opt).__name__} id_emb weight_decay "
                                    f"{loaded_wd} -> {cfg.id_emb_wd}"
                                )
                    elif cfg.explicit_weight_decay and has_wd:
                        loaded_wd = float(pg.get("weight_decay", 0.0))
                        if not math.isclose(loaded_wd, cfg.weight_decay, rel_tol=1e-6, abs_tol=1e-12):
                            if not cfg.allow_resume_override:
                                raise ValueError(
                                    f"Refusing to silently override {type(opt).__name__} weight_decay on --resume "
                                    f"(loaded={loaded_wd}, cli={cfg.weight_decay}). Pass --allow-resume-override."
                                )
                            pg["weight_decay"] = cfg.weight_decay
                            print(
                                f"[Retaim-PT] --allow-resume-override: {type(opt).__name__} weight_decay "
                                f"{loaded_wd} -> {cfg.weight_decay}"
                            )
                    if cfg.explicit_muon_momentum and has_mom:
                        loaded_mom = float(pg["momentum"])
                        if not math.isclose(loaded_mom, cfg.muon_momentum, rel_tol=1e-6, abs_tol=1e-12):
                            if not cfg.allow_resume_override:
                                raise ValueError(
                                    f"Refusing to silently override {type(opt).__name__} momentum on --resume "
                                    f"(loaded={loaded_mom}, cli={cfg.muon_momentum}). Pass --allow-resume-override."
                                )
                            pg["momentum"] = cfg.muon_momentum
                            print(
                                f"[Retaim-PT] --allow-resume-override: {type(opt).__name__} momentum "
                                f"{loaded_mom} -> {cfg.muon_momentum}"
                            )
            reg_net.load_state_dict(ck["reg_state"], strict=True)
            if reg_ema_params is not None and ck.get("reg_ema_params") is not None:
                for dst, src in zip(reg_ema_params, ck["reg_ema_params"]):
                    dst.copy_(src.to(device=device, dtype=torch.float32))
                reg_ema_restored = True
            if ema_params is not None and ck.get("ema_params") is not None:
                for dst, src in zip(ema_params, ck["ema_params"]):
                    dst.copy_(src.to(device=device, dtype=torch.float32))
                ema_restored = True
        else:
            copy_state_into_net_(reg_net, {n: p.detach() for n, p in model.named_parameters()})
        if reg_ema_params is not None and not reg_ema_restored:
            for dst, src in zip(reg_ema_params, reg_net.parameters()):
                dst.copy_(src.detach().float())
        if ema_params is not None and not ema_restored:
            for dst, src in zip(ema_params, model.parameters()):
                dst.copy_(src.detach().float())
        print(f"[Retaim-PT] Resumed from {stem} (update={start_update}, global_steps={global_steps})")
    else:
        copy_state_into_net_(reg_net, {n: p.detach() for n, p in model.named_parameters()})
        if reg_ema_params is not None:
            for dst, src in zip(reg_ema_params, reg_net.parameters()):
                dst.copy_(src.detach().float())

    copy_state_into_net_(infer_net, {n: p.detach() for n, p in model.named_parameters()})

    n = cfg.num_envs
    t_steps = cfg.rollout_steps
    batch_total = n * t_steps
    half = n // 2 if use_ping_pong else n
    assert batch_total % cfg.minibatch_size == 0, (
        f"batch_total ({batch_total}) must be divisible by minibatch_size ({cfg.minibatch_size}) for static CUDA Graphs"
    )
    obs_gpu_dtype = torch.bfloat16 if is_bf16_buf else torch.float32
    reg_gpu_dtype = torch.float32

    cfg.decks_path = _resolve_deck_spec(cfg.decks_path)
    cfg.focus_decks_path = _resolve_deck_spec(cfg.focus_decks_path)
    blend_note = ""
    if cfg.blend_decks_path is not None:
        primary_label = cfg.decks_path or "v7.3"
        cfg.blend_decks_path = _resolve_deck_spec(cfg.blend_decks_path)
        blended_path = _build_blended_deck_toml(
            cfg.decks_path, cfg.blend_decks_path, cfg.blend_ratio
        )
        blend_note = f" (blend={primary_label}@{1.0 - cfg.blend_ratio:.2f}+{cfg.blend_decks_path}@{cfg.blend_ratio:.2f})"
        cfg.decks_path = blended_path

    eff_seed = resolve_resume_seed(cfg.seed, start_update)
    if eff_seed != cfg.seed:
        torch.manual_seed(eff_seed)
        py_rng.seed(eff_seed)
        print(
            f"[Retaim-PT] Resume seed offset: base_seed={cfg.seed} start_update={start_update} -> eff_seed={eff_seed}"
        )

    is_v9 = cfg.arch == "v9"
    is_v12 = cfg.arch == "v12"
    obs_dim = V12_ACTOR_OBS_DIM if is_v12 else ACTOR_OBS_DIM
    tok_dim = V12_NUM_ENTITY_TOKENS if is_v12 else NUM_ENTITY_TOKENS
    priv_dim = (
        V12_PRIVILEGED_DIM
        if is_v12
        else (int(native.V10_PRIVILEGED_DIM) if cfg.schema_version == 10 else PRIVILEGED_DIM)
    )
    env = native.PyBatchEnv(
        n,
        eff_seed,
        cfg.hp_shaping,
        cfg.decks_path,
        cfg.mix_random,
        cfg.mutate_ratio,
        cfg.focus_decks_path,
        cfg.focus_ratio,
        cfg.gamma,
        cfg.schema_version,
    )
    if cfg.v9_curriculum:
        dead_fr_warn = _warn_dead_focus_ratio(cfg)
        if dead_fr_warn is not None:
            print(dead_fr_warn)
        dead_mr_warn = _warn_dead_mix_random(cfg)
        if dead_mr_warn is not None:
            print(dead_mr_warn)
        sharp_spec = (
            str(_resolve_deck_toml_path(cfg.sharp_decks_path)) if cfg.sharp_decks_path is not None else None
        )
        env.configure_v9_curriculum(
            sharp_spec, list(cfg.v9_slice_probs), float(cfg.v9_sharp_mirror_prob)
        )
        print(
            f"[Retaim-PT] Configured v9 4-slice curriculum (sharp={sharp_spec or 'default'}, "
            f"slices={list(cfg.v9_slice_probs)}, sharp_mirror_prob={cfg.v9_sharp_mirror_prob:.3f})"
        )
    has_deck_deskew = (
        cfg.deck_temp_alpha != 1.0
        or cfg.min_char_card_floor
        or cfg.cross_slice_sharp_prob > 0.0
    )
    if has_deck_deskew:
        env.configure_deck_deskew(
            float(cfg.deck_temp_alpha),
            bool(cfg.min_char_card_floor),
            float(cfg.cross_slice_sharp_prob),
        )
        print(
            f"[Retaim-PT] Configured deck de-skew "
            f"(temp_alpha={cfg.deck_temp_alpha:.3f}, min_char_card_floor={cfg.min_char_card_floor}, "
            f"cross_slice_sharp_prob={cfg.cross_slice_sharp_prob:.3f}) | ess={env.deck_pool_ess()}"
        )
    use_lethal_mine = is_v9 and cfg.lethal_mine_cap > 0
    if use_lethal_mine:
        env.enable_lethal_capture(cfg.lethal_mine_cap)
        print(f"[Retaim-PT] Enabled idle-CPU 9-ply lethal capture (cap={cfg.lethal_mine_cap}, coef={cfg.lethal_mine_coef})")

    # Pre-allocated static pinned host double-buffers + CPU GAE/metadata buffers
    buf_a, ptrs_a = alloc_step_host_buf(
        half, is_bf16_buf, pin=use_cuda, priv_dim=priv_dim, schema_version=cfg.schema_version
    )
    buf_b, ptrs_b = (
        alloc_step_host_buf(
            half, is_bf16_buf, pin=use_cuda, priv_dim=priv_dim, schema_version=cfg.schema_version
        )
        if use_ping_pong
        else (buf_a, ptrs_a)
    )
    if use_lethal_mine:
        buf_a["argmax_in"] = torch.empty((half,), dtype=torch.int32, pin_memory=use_cuda)
        if use_ping_pong:
            buf_b["argmax_in"] = torch.empty((half,), dtype=torch.int32, pin_memory=use_cuda)
    lm_cap = cfg.lethal_mine_cap if use_lethal_mine else 0
    lm_obs = torch.zeros((lm_cap, ACTOR_OBS_DIM), dtype=torch.float32) if use_lethal_mine else None
    lm_tok = torch.zeros((lm_cap, NUM_ENTITY_TOKENS), dtype=torch.int32) if use_lethal_mine else None
    lm_eq = torch.zeros((lm_cap, CHAR_EQUIP_SLOTS), dtype=torch.int32) if use_lethal_mine else None
    lm_mask = torch.zeros((lm_cap, ACTION_SPACE_SIZE), dtype=torch.float32) if use_lethal_mine else None
    lm_tgt = torch.full((lm_cap,), -1, dtype=torch.int32) if use_lethal_mine else None
    lm_md = torch.zeros((lm_cap, MY_DECK_SLOTS), dtype=torch.int32) if use_lethal_mine else None
    lethal_executor = ThreadPoolExecutor(max_workers=1) if (use_lethal_mine and use_cuda) else None

    # Static GPU rollout buffers (zero torch.cat copies!)
    gpu_obs = torch.empty((t_steps, n, obs_dim), device=device, dtype=obs_gpu_dtype)
    gpu_tok = torch.empty((t_steps, n, tok_dim), device=device, dtype=torch.int32)
    gpu_eq = torch.empty((t_steps, n, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
    gpu_my_deck = (
        torch.empty((t_steps, n, MY_DECK_SLOTS), device=device, dtype=torch.int32)
        if is_v9
        else None
    )
    gpu_my_pile_bag = (
        torch.empty((t_steps, n, V12_MY_PILE_BAG_SLOTS), device=device, dtype=torch.int32)
        if is_v12
        else None
    )
    gpu_opp_played_bag = (
        torch.empty((t_steps, n, V12_OPP_PLAYED_BAG_SLOTS), device=device, dtype=torch.int32)
        if is_v12
        else None
    )
    gpu_opp_hand = (
        torch.empty((t_steps, n, OPP_HAND_SLOTS), device=device, dtype=torch.int32)
        if cfg.use_critic_opp_hand
        else None
    )
    gpu_priv = torch.empty((t_steps, n, priv_dim), device=device, dtype=obs_gpu_dtype)
    gpu_mask = torch.empty((t_steps, n, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
    h_nrs_cpu = torch.empty((t_steps, n), dtype=torch.uint32) if is_v9 else None
    gpu_nrs = torch.empty((t_steps, n), device=device, dtype=torch.int32) if is_v9 else None
    r0_buf = (
        (R0EpisodeBuffer(n, max_cap=8192, balance_seats=True) if cfg.r0_balance_seats else R0EpisodeBuffer(n, max_cap=8192))
        if (is_v9 and cfg.use_r0_deck_compiler and cfg.r0_aux_coef > 0.0 and cfg.ppg_every > 0)
        else None
    )
    gpu_old_lp = (
        torch.empty((t_steps, n, ACTION_SPACE_SIZE), device=device, dtype=reg_gpu_dtype)
        if use_rnad
        else None
    )
    gpu_reg_lp = (
        torch.empty((batch_total, ACTION_SPACE_SIZE), device=device, dtype=reg_gpu_dtype)
        if use_rnad
        else None
    )
    reg_matches_infer = cfg.resume_path is None
    gpu_act = torch.empty((t_steps, n), device=device, dtype=torch.int32)
    gpu_logp = torch.empty((t_steps, n), device=device, dtype=torch.float32)
    gpu_val = torch.empty((t_steps, n), device=device, dtype=torch.float32)
    gpu_pwin = torch.empty((t_steps, n), device=device, dtype=torch.float32)

    # Static pinned CPU buffers for Rust GAE/EOR/HL-Gauss
    pin_kw = {"pin_memory": use_cuda}
    h_logp = torch.empty((t_steps, n), dtype=torch.float32, **pin_kw)
    h_val = torch.empty((t_steps, n), dtype=torch.float32, **pin_kw)
    h_pwin = torch.empty((t_steps, n), dtype=torch.float32, **pin_kw)
    h_rew = torch.empty((t_steps, n), dtype=torch.float32)
    h_done = torch.empty((t_steps, n), dtype=torch.uint8)
    h_win = torch.empty((t_steps, n), dtype=torch.uint8)
    h_actor = torch.empty((t_steps, n), dtype=torch.uint8)
    h_lm = torch.empty((t_steps, n), dtype=torch.float32)
    h_sp = torch.empty((t_steps, n), dtype=torch.float32)
    h_cur_round = torch.empty((t_steps, n), dtype=torch.uint16)
    h_cur_hp = torch.empty((t_steps, n), dtype=torch.int16)
    h_cur_alive = torch.empty((t_steps, n), dtype=torch.uint8)
    h_fin_hp = torch.empty((t_steps, n), dtype=torch.int16)
    h_fin_alive = torch.empty((t_steps, n), dtype=torch.uint8)
    h_boot_actor = torch.empty((n,), dtype=torch.uint8)
    h_boot_round = torch.empty((n,), dtype=torch.uint16)
    h_boot_hp = torch.empty((n,), dtype=torch.int16)
    h_boot_alive = torch.empty((n,), dtype=torch.uint8)

    h_packed_tgt = torch.empty((batch_total, 9), dtype=torch.float32, **pin_kw)
    h_hl_tgt = torch.empty((batch_total, HL_NUM_BINS), dtype=torch.float32, **pin_kw)
    h_aux_ko = torch.empty((batch_total, 2), dtype=torch.float32, **pin_kw)
    h_aux_surv = torch.empty((batch_total, 6), dtype=torch.float32, **pin_kw)

    belief_col_w = torch.zeros((1, 32), device=device, dtype=torch.float32)
    belief_col_w[:, :8] = 1.0 / 8.0
    belief_col_w[:, 8:] = 1.0 / 24.0
    hl_bin_centers = torch.tensor(native.hl_bin_centers(), device=device, dtype=torch.float32).view(1, HL_NUM_BINS)

    # Static PFSP slice constant: 25% PFSP (or custom ratio for `--frozen-opp`), rest self-play.
    if frozen_opp_active:
        pfsp_envs_total = n if cfg.frozen_opp_ratio >= 1.0 else min(n, max(1, round(n * cfg.frozen_opp_ratio)))
        if pfsp_envs_total >= n and cfg.sp_only_value_loss:
            print(
                "[Retaim-PT] --frozen-opp covers 100% of envs: forcing sp_only_value_loss=False so BR critic trains on lm."
            )
            cfg.sp_only_value_loss = False
    else:
        pfsp_envs_total = (n // 4) if cfg.pfsp_pool_size > 0 else 0
    pfsp_half_lim = min(pfsp_envs_total, half)
    pfsp_b_lim = max(0, pfsp_envs_total - half)
    use_focus = cfg.focus_decks_path is not None
    pfsp_opp_seats_cpu = torch.tensor([(i & 1) ^ 1 for i in range(pfsp_envs_total)], dtype=torch.uint8)
    env_opp_seat = [(i & 1) ^ 1 for i in range(n)]

    def _make_shadow_opp_net() -> AnyNet:
        net = _build_net(opp_net_cfg).to(device).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net

    pfsp_mgr: MultiSlotPfspManager | None = (
        MultiSlotPfspManager(
            cfg.active_pfsp_opps,
            pfsp_envs_total,
            primary_opp_net=opp_net,
            net_factory=_make_shadow_opp_net,
            switch_every=cfg.pfsp_switch_every,
        )
        if (cfg.active_pfsp_opps > 1 and not frozen_opp_active and pfsp_envs_total > 0)
        else None
    )

    # Optional cross-rollout deferred exact-MC value supervision (0% self-bootstrap + 0% T=128 bias).
    use_gpu_deferred_mc = False
    if cfg.deferred_mc_value:
        if cfg.gpu_deferred_mc is True and not use_cuda:
            print("[Retaim-PT] --gpu-deferred-mc requested on non-CUDA device; falling back to CPU DeferredMcBuffer.")
        elif cfg.gpu_deferred_mc is None:
            use_gpu_deferred_mc = bool(use_cuda and n <= 2048)
        else:
            use_gpu_deferred_mc = bool(cfg.gpu_deferred_mc and use_cuda)
    if use_gpu_deferred_mc:
        deferred_buf: DeferredMcBuffer | GpuDeferredMcBuffer | None = GpuDeferredMcBuffer(
            n,
            max_pending_per_env=cfg.def_mc_max_pending,
            max_ready_cap=max(262_144, t_steps * n),
            device=device,
        )
    elif cfg.deferred_mc_value:
        deferred_buf = DeferredMcBuffer(
            n,
            max_pending_per_env=512,
            max_ready_cap=max(262_144, t_steps * n),
        )
    else:
        deferred_buf = None
    use_cpu_def_stage = cfg.deferred_mc_value and not use_gpu_deferred_mc
    h_obs_def = torch.empty((t_steps, n, obs_dim), dtype=obs_gpu_dtype) if use_cpu_def_stage else None
    h_tok_def = torch.empty((t_steps, n, tok_dim), dtype=torch.int32) if use_cpu_def_stage else None
    h_eq_def = torch.empty((t_steps, n, CHAR_EQUIP_SLOTS), dtype=torch.int32) if use_cpu_def_stage else None
    h_priv_def = torch.empty((t_steps, n, priv_dim), dtype=obs_gpu_dtype) if use_cpu_def_stage else None
    h_md_def = torch.empty((t_steps, n, MY_DECK_SLOTS), dtype=torch.int32) if (use_cpu_def_stage and is_v9) else None
    h_mpb_def = (
        torch.empty((t_steps, n, V12_MY_PILE_BAG_SLOTS), dtype=torch.int32)
        if (use_cpu_def_stage and is_v12)
        else None
    )
    h_opb_def = (
        torch.empty((t_steps, n, V12_OPP_PLAYED_BAG_SLOTS), dtype=torch.int32)
        if (use_cpu_def_stage and is_v12)
        else None
    )
    h_oh_def = (
        torch.empty((t_steps, n, OPP_HAND_SLOTS), dtype=torch.int32)
        if (use_cpu_def_stage and cfg.use_critic_opp_hand)
        else None
    )
    h_mask_def = (
        torch.empty((t_steps, n, ACTION_SPACE_SIZE), dtype=torch.bool)
        if (use_cpu_def_stage and cfg.ppg_deferred_anchor)
        else None
    )
    in_mc_weight_t = torch.ones((), device=device, dtype=torch.float32)
    def_mc_weight_t = torch.zeros((), device=device, dtype=torch.float32)
    d_mb_static = max(1, cfg.minibatch_size // 4)
    ga = max(1, int(cfg.grad_accum))
    inv_ga = 1.0 / float(ga)

    # Compiled step closures
    def _rollout_infer_raw(obs_h, tok_h, eq_h, priv_h, msk_h, oh_h=None, md_h=None, mpb_h=None, opb_h=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            if is_v12:
                lp, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_pile_bag_ids=mpb_h, opp_played_bag_ids=opb_h
                )
            elif md_h is not None:
                lp, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
                )
            else:
                lp, v, pw = infer_net.forward_rollout(obs_h, tok_h, eq_h, priv_h, msk_h, opp_hand_ids=oh_h)
            acts, clp = _sample_gumbel_argmax(lp)
            return acts, clp, v, pw

    def _rollout_infer_pfsp_raw(obs_h, tok_h, eq_h, priv_h, msk_h, opp_mask, oh_h=None, md_h=None, mpb_h=None, opb_h=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            lim = opp_mask.shape[0]
            if is_v12:
                lp_l, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_pile_bag_ids=mpb_h, opp_played_bag_ids=opb_h
                )
            elif md_h is not None:
                lp_l, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
                )
            else:
                lp_l, v, pw = infer_net.forward_rollout(obs_h, tok_h, eq_h, priv_h, msk_h, opp_hand_ids=oh_h)
            if isinstance(opp_net, RetaimNetV12):
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                    my_pile_bag_ids=mpb_h[:lim] if mpb_h is not None else None,
                    opp_played_bag_ids=opb_h[:lim] if opb_h is not None else None,
                )
            elif md_h is not None and isinstance(opp_net, RetaimNetV9):
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                    my_deck_ids=md_h[:lim],
                )
            else:
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                )
            acts_l, clp_l = _sample_gumbel_argmax(lp_l)
            acts_o, clp_o = _sample_gumbel_argmax(lp_o)
            acts = acts_l.clone()
            clp = clp_l.clone()
            acts[:lim] = torch.where(opp_mask, acts_o, acts_l[:lim])
            clp[:lim] = torch.where(opp_mask, clp_o, clp_l[:lim])
            return acts, clp, v, pw

    def _rnad_chunk_raw(obs_c, tok_c, eq_c, msk_c, md_c=None, mpb_c=None, opb_c=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            if is_v12:
                lp, _ = reg_net.forward_policy(
                    obs_c, tok_c, eq_c, msk_c, my_pile_bag_ids=mpb_c, opp_played_bag_ids=opb_c
                )
            elif md_c is not None:
                lp, _ = reg_net.forward_policy(obs_c, tok_c, eq_c, msk_c, my_deck_ids=md_c)
            else:
                lp, _ = reg_net.forward_policy(obs_c, tok_c, eq_c, msk_c)
            return lp.to(reg_gpu_dtype)

    def _boot_raw(obs_h, tok_h, eq_h, priv_h, oh_h=None, md_h=None, mpb_h=None, opb_h=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            if is_v12:
                return infer_net.forward_bootstrap(
                    obs_h, tok_h, eq_h, priv_h, my_pile_bag_ids=mpb_h, opp_played_bag_ids=opb_h
                )
            if md_h is not None:
                return infer_net.forward_bootstrap(obs_h, tok_h, eq_h, priv_h, my_deck_ids=md_h, opp_hand_ids=oh_h)
            return infer_net.forward_bootstrap(obs_h, tok_h, eq_h, priv_h, opp_hand_ids=oh_h)

    def _rollout_infer_save_old_lp_raw(obs_h, tok_h, eq_h, priv_h, msk_h, oh_h=None, md_h=None, mpb_h=None, opb_h=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            if is_v12:
                lp, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_pile_bag_ids=mpb_h, opp_played_bag_ids=opb_h
                )
            elif md_h is not None:
                lp, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
                )
            else:
                lp, v, pw = infer_net.forward_rollout(obs_h, tok_h, eq_h, priv_h, msk_h, opp_hand_ids=oh_h)
            acts, clp = _sample_gumbel_argmax(lp)
            safe_old = torch.where(msk_h > 0.5, lp, 0.0).to(reg_gpu_dtype)
            return acts, clp, v, pw, safe_old

    def _rollout_infer_with_old_lp_raw(obs_h, tok_h, eq_h, priv_h, msk_h, opp_mask, oh_h=None, md_h=None, mpb_h=None, opb_h=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            lim = opp_mask.shape[0]
            if is_v12:
                lp_l, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_pile_bag_ids=mpb_h, opp_played_bag_ids=opb_h
                )
            elif md_h is not None:
                lp_l, v, pw = infer_net.forward_rollout(
                    obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
                )
            else:
                lp_l, v, pw = infer_net.forward_rollout(obs_h, tok_h, eq_h, priv_h, msk_h, opp_hand_ids=oh_h)
            if isinstance(opp_net, RetaimNetV12):
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                    my_pile_bag_ids=mpb_h[:lim] if mpb_h is not None else None,
                    opp_played_bag_ids=opb_h[:lim] if opb_h is not None else None,
                )
            elif md_h is not None and isinstance(opp_net, RetaimNetV9):
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                    my_deck_ids=md_h[:lim],
                )
            else:
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                )
            acts_l, clp_l = _sample_gumbel_argmax(lp_l)
            acts_o, clp_o = _sample_gumbel_argmax(lp_o)
            acts = acts_l.clone()
            clp = clp_l.clone()
            acts[:lim] = torch.where(opp_mask, acts_o, acts_l[:lim])
            clp[:lim] = torch.where(opp_mask, clp_o, clp_l[:lim])
            safe_old = torch.where(msk_h > 0.5, lp_l, 0.0).to(reg_gpu_dtype)
            return acts, clp, v, pw, safe_old

    rollout_infer = _maybe_compile(_rollout_infer_raw, cfg.compile_mode, device)
    rollout_infer_pfsp = _maybe_compile(_rollout_infer_pfsp_raw, cfg.compile_mode, device)
    rollout_infer_save_old = _maybe_compile(_rollout_infer_save_old_lp_raw, cfg.compile_mode, device)
    rollout_infer_pfsp_save_old = _maybe_compile(_rollout_infer_with_old_lp_raw, cfg.compile_mode, device)
    # Dedicated static-shape half-B closures when `0 < pfsp_b_lim < pfsp_half_lim` (avoids Dynamo recompile).
    use_distinct_pfsp_b = 0 < pfsp_b_lim < pfsp_half_lim
    rollout_infer_pfsp_b = (
        _maybe_compile(_rollout_infer_pfsp_raw, cfg.compile_mode, device)
        if use_distinct_pfsp_b
        else rollout_infer_pfsp
    )
    rollout_infer_pfsp_save_old_b = (
        _maybe_compile(_rollout_infer_with_old_lp_raw, cfg.compile_mode, device)
        if use_distinct_pfsp_b
        else rollout_infer_pfsp_save_old
    )

    def _rollout_infer_lethal_raw(obs_h, tok_h, eq_h, priv_h, msk_h, oh_h, md_h):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            lp_l, v, pw = infer_net.forward_rollout(
                obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
            )
            acts_l, clp_l = _sample_gumbel_argmax(lp_l)
            argmax_l = lp_l.argmax(dim=-1).to(torch.int32)
            return acts_l, clp_l, v, pw, argmax_l

    def _rollout_infer_lethal_save_old_raw(obs_h, tok_h, eq_h, priv_h, msk_h, oh_h, md_h):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            lp_l, v, pw = infer_net.forward_rollout(
                obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
            )
            acts_l, clp_l = _sample_gumbel_argmax(lp_l)
            argmax_l = lp_l.argmax(dim=-1).to(torch.int32)
            safe_old = torch.where(msk_h > 0.5, lp_l, 0.0).to(reg_gpu_dtype)
            return acts_l, clp_l, v, pw, argmax_l, safe_old

    def _rollout_infer_lethal_pfsp_raw(obs_h, tok_h, eq_h, priv_h, msk_h, opp_mask, oh_h, md_h):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            lim = opp_mask.shape[0]
            lp_l, v, pw = infer_net.forward_rollout(
                obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
            )
            if isinstance(opp_net, RetaimNetV9):
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                    my_deck_ids=md_h[:lim],
                )
            else:
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                )
            acts_l, clp_l = _sample_gumbel_argmax(lp_l)
            acts_o, clp_o = _sample_gumbel_argmax(lp_o)
            argmax_l = lp_l.argmax(dim=-1).to(torch.int32)
            acts = acts_l.clone()
            clp = clp_l.clone()
            argmax_out = argmax_l.clone()
            acts[:lim] = torch.where(opp_mask, acts_o, acts_l[:lim])
            clp[:lim] = torch.where(opp_mask, clp_o, clp_l[:lim])
            argmax_out[:lim] = torch.where(opp_mask, torch.full_like(argmax_l[:lim], -1), argmax_l[:lim])
            return acts, clp, v, pw, argmax_out

    def _rollout_infer_lethal_pfsp_save_old_raw(obs_h, tok_h, eq_h, priv_h, msk_h, opp_mask, oh_h, md_h):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
            lim = opp_mask.shape[0]
            lp_l, v, pw = infer_net.forward_rollout(
                obs_h, tok_h, eq_h, priv_h, msk_h, my_deck_ids=md_h, opp_hand_ids=oh_h
            )
            if isinstance(opp_net, RetaimNetV9):
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                    my_deck_ids=md_h[:lim],
                )
            else:
                lp_o, _ = opp_net.forward_policy(
                    obs_h[:lim],
                    tok_h[:lim],
                    eq_h[:lim],
                    msk_h[:lim],
                )
            acts_l, clp_l = _sample_gumbel_argmax(lp_l)
            acts_o, clp_o = _sample_gumbel_argmax(lp_o)
            argmax_l = lp_l.argmax(dim=-1).to(torch.int32)
            acts = acts_l.clone()
            clp = clp_l.clone()
            argmax_out = argmax_l.clone()
            acts[:lim] = torch.where(opp_mask, acts_o, acts_l[:lim])
            clp[:lim] = torch.where(opp_mask, clp_o, clp_l[:lim])
            argmax_out[:lim] = torch.where(opp_mask, torch.full_like(argmax_l[:lim], -1), argmax_l[:lim])
            safe_old = torch.where(msk_h > 0.5, lp_l, 0.0).to(reg_gpu_dtype)
            return acts, clp, v, pw, argmax_out, safe_old

    rollout_infer_lethal = (
        _maybe_compile(_rollout_infer_lethal_raw, cfg.compile_mode, device) if use_lethal_mine else None
    )
    rollout_infer_lethal_save_old = (
        _maybe_compile(_rollout_infer_lethal_save_old_raw, cfg.compile_mode, device)
        if use_lethal_mine
        else None
    )
    rollout_infer_lethal_pfsp = (
        _maybe_compile(_rollout_infer_lethal_pfsp_raw, cfg.compile_mode, device) if use_lethal_mine else None
    )
    rollout_infer_lethal_pfsp_save_old = (
        _maybe_compile(_rollout_infer_lethal_pfsp_save_old_raw, cfg.compile_mode, device)
        if use_lethal_mine
        else None
    )
    rollout_infer_lethal_pfsp_b = (
        _maybe_compile(_rollout_infer_lethal_pfsp_raw, cfg.compile_mode, device)
        if (use_lethal_mine and use_distinct_pfsp_b)
        else rollout_infer_lethal_pfsp
    )
    rollout_infer_lethal_pfsp_save_old_b = (
        _maybe_compile(_rollout_infer_lethal_pfsp_save_old_raw, cfg.compile_mode, device)
        if (use_lethal_mine and use_distinct_pfsp_b)
        else rollout_infer_lethal_pfsp_save_old
    )
    rnad_chunk = _maybe_compile(_rnad_chunk_raw, cfg.compile_mode, device)
    boot_fn = _maybe_compile(_boot_raw, cfg.compile_mode, device)

    def _def_val_bwd_raw(d_obs, d_tok, d_eq, d_priv, d_z, def_w, d_md=None, d_oh=None, d_mpb=None, d_opb=None):
        use_amp = amp_dtype is not None and d_obs.is_cuda
        d_iaac_l = None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if is_v12:
                d_ow_l, d_pw_l = model.forward_win_heads(
                    d_obs, d_tok, d_eq, d_priv, my_pile_bag_ids=d_mpb, opp_played_bag_ids=d_opb
                )
            elif is_v9:
                d_ow_l, d_iaac_l, d_pw_l = model.forward_deferred_win_heads(
                    d_obs,
                    d_tok,
                    d_eq,
                    d_priv,
                    my_deck_ids=d_md,
                    opp_hand_ids=d_oh,
                    use_live_encoder=True,
                )
            elif d_md is not None:
                d_ow_l, d_pw_l = model.forward_win_heads(d_obs, d_tok, d_eq, d_priv, my_deck_ids=d_md)
            else:
                d_ow_l, d_pw_l = model.forward_win_heads(d_obs, d_tok, d_eq, d_priv)
        d_ow_loss = F.binary_cross_entropy_with_logits(d_ow_l, d_z)
        d_teacher_l = (
            d_iaac_l
            if (cfg.use_iaac_pwin_teacher and is_v9 and d_iaac_l is not None and d_oh is not None)
            else d_ow_l
        )
        d_pw_tgt = cfg.pwin_z_weight * d_z + (1.0 - cfg.pwin_z_weight) * torch.sigmoid(d_teacher_l.detach())
        d_pw_loss = F.binary_cross_entropy_with_logits(d_pw_l, d_pw_tgt)
        d_base = 0.5 * d_ow_loss + d_pw_loss
        if d_iaac_l is not None:
            d_base = d_base + V9_IAAC_WIN_COEF * F.binary_cross_entropy_with_logits(d_iaac_l, d_z)
        d_loss = d_base * cfg.vf_coef * def_w
        (d_loss * inv_ga).backward()
        return d_loss.detach()

    def_val_bwd_step = (
        _maybe_compile(_def_val_bwd_raw, cfg.compile_mode, device)
        if cfg.deferred_mc_value
        else None
    )

    def _def_ppg_bwd_raw(d_obs, d_tok, d_eq, d_priv, d_z, d_mask, d_anc_lp, def_w, d_md=None, d_oh=None, d_mpb=None, d_opb=None):
        use_amp = amp_dtype is not None and d_obs.is_cuda
        d_iaac_l = None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if is_v12:
                d_lp, _ = model.forward_policy(
                    d_obs, d_tok, d_eq, d_mask, my_pile_bag_ids=d_mpb, opp_played_bag_ids=d_opb
                )
                d_ow_l, d_pw_l = model.forward_win_heads(
                    d_obs, d_tok, d_eq, d_priv, my_pile_bag_ids=d_mpb, opp_played_bag_ids=d_opb
                )
            elif is_v9:
                d_ow_l, d_iaac_l, d_pw_l, d_lp = model.forward_deferred_ppg_heads(
                    d_obs,
                    d_tok,
                    d_eq,
                    d_priv,
                    d_mask,
                    my_deck_ids=d_md,
                    opp_hand_ids=d_oh,
                    use_live_encoder=True,
                    ir_slot_dropout=cfg.ppg_ir_slot_dropout,
                    ppg_id_dropout=cfg.ppg_id_dropout,
                    ppg_char_id_dropout=cfg.ppg_char_id_dropout,
                    apply_deck_dropout=True,
                )
            elif d_md is not None:
                d_lp, _ = model.forward_policy(d_obs, d_tok, d_eq, d_mask, my_deck_ids=d_md)
                d_ow_l, d_pw_l = model.forward_win_heads(d_obs, d_tok, d_eq, d_priv, my_deck_ids=d_md)
            else:
                d_lp, _ = model.forward_policy(d_obs, d_tok, d_eq, d_mask)
                d_ow_l, d_pw_l = model.forward_win_heads(d_obs, d_tok, d_eq, d_priv)
        d_ow_loss = F.binary_cross_entropy_with_logits(d_ow_l, d_z)
        d_teacher_l = (
            d_iaac_l
            if (cfg.use_iaac_pwin_teacher and is_v9 and d_iaac_l is not None and d_oh is not None)
            else d_ow_l
        )
        d_pw_tgt = cfg.pwin_z_weight * d_z + (1.0 - cfg.pwin_z_weight) * torch.sigmoid(d_teacher_l.detach())
        d_pw_loss = F.binary_cross_entropy_with_logits(d_pw_l, d_pw_tgt)
        d_base = 0.5 * d_ow_loss + d_pw_loss
        if d_iaac_l is not None:
            d_base = d_base + V9_IAAC_WIN_COEF * F.binary_cross_entropy_with_logits(d_iaac_l, d_z)
        m_bool = d_mask > 0.5
        anc_f = torch.where(m_bool, d_anc_lp.float(), torch.zeros_like(d_lp))
        cur_f = torch.where(m_bool, d_lp.float(), torch.zeros_like(d_lp))
        anc_p = torch.where(m_bool, torch.exp(anc_f), torch.zeros_like(d_lp))
        d_bc_kl = (anc_p * (anc_f - cur_f)).sum(dim=1).mean()
        d_loss = (d_base * cfg.vf_coef + d_bc_kl * cfg.ppg_beta_kl) * def_w
        (d_loss * inv_ga).backward()
        return d_loss.detach()

    def_ppg_bwd_step = (
        _maybe_compile(_def_ppg_bwd_raw, cfg.compile_mode, device)
        if (cfg.deferred_mc_value and cfg.ppg_deferred_anchor and cfg.ppg_every > 0)
        else None
    )

    def _fwd_bwd_raw(
        obs_m, tok_m, eq_m, priv_m, msk_m, act_m, tgt_m, hl_m, ko_m, surv_m, reg_m, base_m, ent_c, lam_kl, ds_m, oh_m, mcg_m, md_m=None, mpb_m=None, opb_m=None
    ):
        loss, metrics = _compute_ppo_loss(
            model, obs_m, tok_m, eq_m, priv_m, msk_m, act_m, tgt_m, hl_m, ko_m, surv_m, reg_m,
            belief_col_w, hl_bin_centers, cfg.clip_coef, cfg.vf_coef, cfg.belief_coef,
            ent_c, lam_kl, amp_dtype,
            sp_only_value_loss=cfg.sp_only_value_loss,
            pwin_z_weight=cfg.pwin_z_weight,
            base_lp=base_m,
            imex_rnad=cfg.imex_rnad,
            imex_h_eff=cfg.imex_h_eff,
            downside_tgt=ds_m,
            opp_hand=oh_m,
            mc_grounded=mcg_m,
            in_mc_weight=in_mc_weight_t,
            my_deck=md_m,
            use_iaac_pwin_teacher=cfg.use_iaac_pwin_teacher,
            mask_adt_entropy=cfg.mask_adt_entropy,
            select_ent_floor=cfg.select_ent_floor,
            select_ent_target_ratio=cfg.select_ent_target_ratio,
            my_pile_bag=mpb_m,
            opp_played_bag=opb_m,
        )
        (loss * inv_ga).backward()
        return metrics.clone()

    fwd_bwd_step = _maybe_compile(_fwd_bwd_raw, cfg.compile_mode, device)

    def _ppg_aux_raw(obs_m, tok_m, eq_m, priv_m, msk_m, tgt_m, hl_m, ko_m, surv_m, anc_m, ds_m, oh_m, mcg_m, md_m=None, nrs_m=None, act_id_m=None, mpb_m=None, opb_m=None):
        aux_loss = _compute_ppg_aux_loss(
            model,
            obs_m,
            tok_m,
            eq_m,
            priv_m,
            msk_m,
            tgt_m,
            hl_m,
            ko_m,
            surv_m,
            anc_m,
            belief_col_w,
            cfg.vf_coef,
            cfg.belief_coef,
            cfg.ppg_beta_kl,
            amp_dtype,
            sp_only_value_loss=cfg.sp_only_value_loss,
            pwin_z_weight=cfg.pwin_z_weight,
            downside_tgt=ds_m,
            opp_hand=oh_m,
            mc_grounded=mcg_m,
            in_mc_weight=in_mc_weight_t,
            my_deck=md_m,
            cur_nrs=nrs_m,
            actor_ids=act_id_m,
            ppg_id_dropout=cfg.ppg_id_dropout,
            ppg_char_id_dropout=cfg.ppg_char_id_dropout,
            ppg_ir_slot_dropout=cfg.ppg_ir_slot_dropout,
            nrs_aux_coef=cfg.nrs_aux_coef,
            gts_ir_aux_coef=cfg.gts_ir_aux_coef,
            use_iaac_pwin_teacher=cfg.use_iaac_pwin_teacher,
            mask_adt_entropy=cfg.mask_adt_entropy,
            my_pile_bag=mpb_m,
            opp_played_bag=opb_m,
        )
        (aux_loss * inv_ga).backward()
        return aux_loss.detach()

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    def _ppg_anchor_raw(obs_m, tok_m, eq_m, msk_m, md_m=None, mpb_m=None, opb_m=None):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
            if is_v12:
                alp, _ = raw_model.forward_policy(
                    obs_m, tok_m, eq_m, msk_m, my_pile_bag_ids=mpb_m, opp_played_bag_ids=opb_m
                )
            elif md_m is not None:
                alp, _ = raw_model.forward_policy(obs_m, tok_m, eq_m, msk_m, my_deck_ids=md_m)
            else:
                alp, _ = raw_model.forward_policy(obs_m, tok_m, eq_m, msk_m)
            return torch.where(msk_m > 0.5, alp.float(), 0.0).to(reg_gpu_dtype)

    ppg_aux_step = _maybe_compile(_ppg_aux_raw, cfg.compile_mode, device) if cfg.ppg_every > 0 else None
    ppg_anchor_step = _maybe_compile(_ppg_anchor_raw, cfg.compile_mode, device) if cfg.ppg_every > 0 else None
    # Static 0-D GPU tensors prevent Dynamo recompiles/guards as schedules vary `ent_coef`/`lambda_kl`.
    ent_c_t = torch.zeros((), device=device, dtype=torch.float32)
    lam_kl_t = torch.zeros((), device=device, dtype=torch.float32)

    mark_step = (
        torch.compiler.cudagraph_mark_step_begin
        if (use_cuda and cfg.compile_mode in ("reduce-overhead", "max-autotune"))
        else (lambda: None)
    )

    copy_stream = torch.cuda.Stream(device=device) if use_cuda else None
    rnad_stream = torch.cuda.Stream(device=device) if use_cuda else None
    copy_events = (
        (torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False))
        if use_cuda
        else None
    )
    copy_pending = [False, False]
    roll_done_ev = torch.cuda.Event(enable_timing=False) if use_cuda else None
    rnad_done_ev = torch.cuda.Event(enable_timing=False) if use_cuda else None
    executor = ThreadPoolExecutor(max_workers=1) if use_ping_pong else None

    peg_helper = PastExtragradientHelper(beta=cfg.peg_beta) if cfg.peg_beta > 0.0 else None
    aa_acc = AndersonAccelerator(m=cfg.aa_window) if cfg.aa_window >= 2 else None
    spot_watcher = SpotPreemptionWatcher(poll_interval_s=1.0, enable_gcp_poll=use_cuda)
    spot_watcher.start()
    use_zero_sync_skip = use_cuda and cfg.optimizer in ("adamw", "sliced-soap", "sliced-muon")
    zero_sync_scale_one = (
        torch.ones((), device=device, dtype=torch.float32) if use_zero_sync_skip else None
    )
    save_stem = ckpt_stem(cfg.save_path)
    metrics_path = Path(f"{save_stem}.metrics.jsonl")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as mf:
        mf.write(
            json.dumps(
                {
                    "type": "config",
                    "arch_name": _arch_name_for_cfg(net_cfg),
                    "git_sha": git_sha,
                    "raw_decks_spec": raw_decks_spec,
                    **asdict(cfg),
                }
            )
            + "\n"
        )

    deck_contract = _summarize_deck_pool_contract(cfg.decks_path)
    if deck_contract is not None:
        print(
            f"[Retaim-PT] DeckPool: n={deck_contract['n']} ESS={deck_contract['ess']:.1f} "
            f"({deck_contract['ess_pct']:.1f}%) w={deck_contract['w_min']:.4g}..{deck_contract['w_max']:.4g} "
            f"clamped(<0.01)={deck_contract['clamped']} meta20_share={deck_contract['meta20_share_pct']:.1f}%"
        )
        if deck_contract["clamped"] > 0:
            print(
                f"[warn] DeckPool {deck_contract['path']} has {deck_contract['clamped']} deck(s) "
                "with weight < 0.01 that Rust DeckPool will floor to 0.01!"
            )

    if cfg.exploiter_ratio > 0.0 and cfg.focus_decks_path is None and cfg.pfsp_pool_size > 0:
        print(
            f"[Retaim-PT] exploiter_ratio={cfg.exploiter_ratio} active on overall lowest ema_wr "
            "(focus_decks_path=None)."
        )
    print(
        f"[Retaim-PT] torch={torch.__version__} device={device} amp={amp_dtype} arch={cfg.arch} "
        f"attn={cfg.attn_backend} compile={cfg.compile_mode} opt={cfg.optimizer} sched={cfg.lr_schedule} "
        f"sp_val={cfg.sp_only_value_loss} pz={cfg.pwin_z_weight} reg_tau={cfg.reg_ema_tau} "
        f"fp8={cfg.fp8} relu_sq={cfg.use_relu_sq} "
        f"ffn_mult={cfg.ffn_mult} a_h3={cfg.actor_h3_blocks} c_h3={cfg.critic_h3_blocks} id_drop={cfg.id_dropout} "
        f"pingpong={use_ping_pong} | "
        f"envs={n} T={t_steps} mb={cfg.minibatch_size}x{ga} d={cfg.d_model} h={cfg.n_heads} L={cfg.n_layers} | "
        f"decks={env.deck_source()} ({env.num_decks()}){blend_note}"
    )

    # Initial reset
    env.reset_range_into_ptrs(0, half, ptrs_a)
    if use_ping_pong:
        env.reset_range_into_ptrs(half, n, ptrs_b)

    if cfg.target_updates is not None:
        if cfg.target_updates <= start_update:
            raise ValueError(
                f"--target-updates={cfg.target_updates} must be > start_update={start_update}"
            )
        total_target_updates = cfg.target_updates
    else:
        total_target_updates = start_update + cfg.total_updates
    total_run_updates = total_target_updates - start_update
    loop_end_upd = (
        min(total_target_updates, cfg.stop_at_update)
        if cfg.stop_at_update is not None
        else total_target_updates
    )
    if loop_end_upd <= start_update:
        raise ValueError(
            f"--stop-at-update={cfg.stop_at_update} (effective {loop_end_upd}) must be > start_update={start_update}"
        )
    total_target_steps = total_target_updates * batch_total
    ent_end_eff_init = (cfg.ent_coef * 0.15) if cfg.ent_coef_end is None else cfg.ent_coef_end
    eff_warmup_init = (
        cfg.warmup_updates
        if total_target_updates >= max(50, cfg.warmup_updates * 2)
        else 0
    )
    wsd_decay_start = max(eff_warmup_init, total_target_updates - max(1, round(total_target_updates * 0.15)))
    decay_start = wsd_decay_start if cfg.lr_schedule == "wsd" else eff_warmup_init
    print(
        f"[Retaim-PT] Run bounds: start_upd={start_update} -> stop_upd={loop_end_upd} "
        f"(target_upd={total_target_updates}, delta={total_run_updates}, sched={cfg.lr_schedule}, warmup={eff_warmup_init}, "
        f"decay={decay_start}..{total_target_updates - 1}, "
        f"ema_taper={'on(->0.80)' if (cfg.lr_schedule == 'wsd' and cfg.ema_decay > 0.80) else 'off'})"
    )
    milestone_idxs = [
        0,
        min(1, total_target_updates - 1),
        total_target_updates // 2,
        min(total_target_updates - 1, int(total_target_updates * 0.85)),
        total_target_updates - 1,
    ]
    milestone_strs = []
    seen_m: set[int] = set()
    for m_idx in milestone_idxs:
        if m_idx in seen_m:
            continue
        seen_m.add(m_idx)
        m_lr = compute_lr(m_idx, total_target_updates, cfg.lr, eff_warmup_init, 0.10, cfg.lr_schedule)
        m_ent = compute_ent_coef(
            m_idx, total_target_updates, cfg.ent_coef, ent_end_eff_init, cfg.lr_schedule, eff_warmup_init
        )
        m_eta = compute_rnad_eta(
            m_idx,
            total_target_updates,
            cfg.rnad_eta,
            cfg.rnad_eta_end,
            cfg.ent_coef,
            ent_end_eff_init,
            schedule=cfg.lr_schedule,
            warmup_updates=eff_warmup_init,
        )
        milestone_strs.append(f"u{m_idx}(lr={m_lr:.2e},ent={m_ent:.4f},eta={m_eta:.4f})")
    print(f"[Retaim-PT] Schedule({cfg.lr_schedule}) milestones: " + " | ".join(milestone_strs))
    start_time = time.perf_counter()
    opp_mask_a = torch.zeros((pfsp_half_lim,), device=device, dtype=torch.bool)
    opp_mask_b = torch.zeros((pfsp_b_lim,), device=device, dtype=torch.bool)

    def _copy_obs_to_gpu(
        t: int, sl: slice, buf: dict[str, torch.Tensor], opp_idx: int | None = None
    ):
        ctx = torch.cuda.stream(copy_stream) if copy_stream is not None else nullcontext()
        with ctx:
            gpu_obs[t, sl].copy_(buf["obs"], non_blocking=use_cuda)
            gpu_tok[t, sl].copy_(buf["tok"], non_blocking=use_cuda)
            gpu_eq[t, sl].copy_(buf["eq"], non_blocking=use_cuda)
            if gpu_my_deck is not None:
                gpu_my_deck[t, sl].copy_(buf["my_deck"], non_blocking=use_cuda)
            if gpu_my_pile_bag is not None:
                gpu_my_pile_bag[t, sl].copy_(buf["my_pile_bag"], non_blocking=use_cuda)
            if gpu_opp_played_bag is not None:
                gpu_opp_played_bag[t, sl].copy_(buf["opp_played_bag"], non_blocking=use_cuda)
            if gpu_opp_hand is not None:
                gpu_opp_hand[t, sl].copy_(buf["opp_hand"], non_blocking=use_cuda)
            gpu_priv[t, sl].copy_(buf["priv"], non_blocking=use_cuda)
            gpu_mask[t, sl].copy_(buf["mask"], non_blocking=use_cuda)
        if copy_stream is not None and copy_events is not None:
            is_b = 1 if (sl.start or 0) >= half else 0
            copy_events[is_b].record(copy_stream)
            copy_pending[is_b] = True
        if h_obs_def is not None and h_tok_def is not None and h_eq_def is not None and h_priv_def is not None:
            h_obs_def[t, sl].copy_(buf["obs"])
            h_tok_def[t, sl].copy_(buf["tok"])
            h_eq_def[t, sl].copy_(buf["eq"])
            h_priv_def[t, sl].copy_(buf["priv"])
            if h_md_def is not None:
                h_md_def[t, sl].copy_(buf["my_deck"])
            if h_mpb_def is not None:
                h_mpb_def[t, sl].copy_(buf["my_pile_bag"])
            if h_opb_def is not None:
                h_opb_def[t, sl].copy_(buf["opp_played_bag"])
            if h_oh_def is not None:
                h_oh_def[t, sl].copy_(buf["opp_hand"])
            if h_mask_def is not None:
                h_mask_def[t, sl].copy_(buf["mask"] > 0.5)
        if r0_buf is not None and r0_buf._pending:
            start_i = sl.start or 0
            stop_i = sl.stop if sl.stop is not None else n
            skip_pfsp = cfg.sp_only_value_loss and opp_idx is not None
            for gi in [gi for gi in list(r0_buf._pending) if start_i <= gi < stop_i]:
                if skip_pfsp and gi < pfsp_envs_total:
                    r0_buf._pending.discard(gi)
                    continue
                loc = gi - start_i
                r0_buf.capture_start(
                    gi,
                    buf["tok"][loc],
                    buf["my_deck"][loc],
                    int(buf["next_actors"][loc].item()),
                )

    def _store_step_meta(t: int, sl: slice, buf: dict[str, torch.Tensor], opp_idx: int | None):
        h_actor[t, sl].copy_(buf["next_actors"])
        h_cur_round[t, sl].copy_(buf["cur_rounds"])
        h_cur_hp[t, sl].copy_(buf["cur_hp_diff"])
        h_cur_alive[t, sl].copy_(buf["cur_alive"])
        if h_nrs_cpu is not None:
            h_nrs_cpu[t, sl].copy_(buf["cur_nrs"])
        start_i = sl.start or 0
        stop_i = sl.stop if sl.stop is not None else n
        if opp_idx is None or start_i >= pfsp_envs_total:
            h_lm[t, sl].fill_(1.0)
            h_sp[t, sl].fill_(1.0)
        else:
            p_end = min(pfsp_envs_total, stop_i)
            cnt = p_end - start_i
            is_opp = buf["next_actors"][:cnt] == pfsp_opp_seats_cpu[start_i:p_end]
            h_lm[t, start_i:p_end].copy_((~is_opp).float())
            h_sp[t, start_i:p_end].zero_()
            if p_end < stop_i:
                h_lm[t, p_end:stop_i].fill_(1.0)
                h_sp[t, p_end:stop_i].fill_(1.0)

    def _record_done_meta(t: int, sl: slice, buf: dict[str, torch.Tensor], opp_idx: int | None):
        h_rew[t, sl].copy_(buf["rewards"])
        h_done[t, sl].copy_(buf["dones"])
        h_win[t, sl].copy_(buf["winners"])
        h_fin_hp[t, sl].copy_(buf["fin_hp_diff"])
        h_fin_alive[t, sl].copy_(buf["fin_alive"])
        dones = buf["dones"]
        if not dones.any():
            return 0, 0, 0.0, 0, 0, 0.0, 0, 0.0, 0, 0, [0, 0, 0, 0], 0
        nz = dones.nonzero(as_tuple=False).squeeze(-1).tolist()
        rounds_sum = 0
        done_cnt = len(nz)
        focus_cnt = 0
        focus_wins = 0.0
        pfsp_cnt = 0
        pfsp_wins = 0.0
        pfsp_f_cnt = 0
        pfsp_f_wins = 0.0
        sp_s0_done = 0
        sp_s0_wins = 0
        round_bins = [0, 0, 0, 0]  # r<=3, r=4, r=5, r>=6
        draws_cnt = 0
        start_i = sl.start or 0
        winners = buf["winners"]
        f_rounds = buf["fin_rounds"]
        f_focus = buf["fin_focus"]
        for loc in nz:
            gi = start_i + loc
            w = int(winners[loc].item())
            fr = int(f_rounds[loc].item())
            if r0_buf is not None:
                is_pfsp_env = opp_idx is not None and gi < pfsp_envs_total
                is_sp_env = not (cfg.sp_only_value_loss and is_pfsp_env)
                if cfg.r0_balance_seats:
                    l_seat = (1 - env_opp_seat[gi]) if (is_pfsp_env and not cfg.sp_only_value_loss) else None
                    r0_buf.finish_env(
                        gi, w, fr, int(buf["fin_ko_who"][loc].item()), record=is_sp_env, learner_seat=l_seat
                    )
                else:
                    r0_buf.finish_env(gi, w, fr, int(buf["fin_ko_who"][loc].item()), record=is_sp_env)
            rounds_sum += fr
            if fr <= 3:
                round_bins[0] += 1
            elif fr == 4:
                round_bins[1] += 1
            elif fr == 5:
                round_bins[2] += 1
            else:
                round_bins[3] += 1
            if w > 1:
                draws_cnt += 1
            fs = int(f_focus[loc].item())
            is_focus = fs in (0, 1)
            if is_focus:
                focus_cnt += 1
                focus_wins += 1.0 if w == fs else (0.5 if w > 1 else 0.0)
            if opp_idx is not None and gi < pfsp_envs_total:
                os_seat = env_opp_seat[gi]
                l_score = 0.5 if w > 1 else (1.0 if w != os_seat else 0.0)
                pfsp_cnt += 1
                pfsp_wins += l_score
                if is_focus:
                    pfsp_f_cnt += 1
                    pfsp_f_wins += l_score
                if pfsp_mgr is not None:
                    ep_pfsp_done_envs.append(gi)
                    ep_pfsp_done_scores.append(l_score)
                    ep_pfsp_done_focus.append(is_focus)
            else:
                sp_s0_done += 1
                if w == 0:
                    sp_s0_wins += 1
        return (
            done_cnt,
            rounds_sum,
            focus_wins,
            focus_cnt,
            pfsp_cnt,
            pfsp_wins,
            pfsp_f_cnt,
            pfsp_f_wins,
            sp_s0_done,
            sp_s0_wins,
            round_bins,
            draws_cnt,
        )

    last_done_upd = start_update
    last_saved_upd = start_update
    active_opp_id: int | None = None
    health_gate = HealthGateState(
        cfg=HealthGateConfig(ppo_epochs=cfg.ppo_epochs),
        pg_losses_window=restored_pg_losses_window,
        pg_window_checked=restored_pg_window_checked,
        markout_consec_fails=restored_markout_consec_fails,
        r3p_brier_consec_fails=restored_r3p_brier_consec_fails,
        trunk_rms_base=restored_trunk_rms_base,
    )
    try:
        for upd in range(start_update, loop_end_upd):
            if spot_watcher.should_stop():
                print(
                    f"[Retaim-PT] Stop/preemption ({spot_watcher.reason}) observed at upd={upd}; saving checkpoint..."
                )
                break
            t_upd0 = time.perf_counter()
            update = upd + 1
            eff_warmup = (
                cfg.warmup_updates
                if total_target_updates >= max(50, cfg.warmup_updates * 2)
                else 0
            )
            cur_lr = compute_lr(
                upd,
                total_target_updates,
                cfg.lr,
                eff_warmup,
                min_lr_frac=0.10,
                schedule=cfg.lr_schedule,
            )
            for opt in optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))
            ent_end_eff = (cfg.ent_coef * 0.15) if cfg.ent_coef_end is None else cfg.ent_coef_end
            cur_ent_coef = compute_ent_coef(
                upd,
                total_target_updates,
                cfg.ent_coef,
                ent_end_eff,
                schedule=cfg.lr_schedule,
                warmup_updates=eff_warmup,
            )
            cur_rnad_eta = compute_rnad_eta(
                upd,
                total_target_updates,
                cfg.rnad_eta,
                cfg.rnad_eta_end,
                cfg.ent_coef,
                ent_end_eff,
                schedule=cfg.lr_schedule,
                warmup_updates=eff_warmup,
            )

            # Linearly anneal potential-based `hp_shaping` -> 0.0 over first 25M absolute steps.
            shape_scale = compute_hp_shaping_scale(
                global_steps,
                is_resume=cfg.resume_path is not None,
                continuous_on_resume=cfg.resume_continuous_hp_shaping,
                start_update=start_update,
                fallback_steps_per_update=n * t_steps,
            )
            env.set_hp_shaping(cfg.hp_shaping * shape_scale)

            # Sync R-NaD reference policy BEFORE rollout (hard sync when `reg_ema_tau <= 0.0`).
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            if (
                use_rnad
                and cfg.reg_ema_tau <= 0.0
                and cfg.rnad_sync_every > 0
                and update > 1
                and (update - 1) % cfg.rnad_sync_every == 0
            ):
                if isinstance(raw_model, RetaimNetV9):
                    raw_model.refresh_baked_gts_sem_()
                copy_state_into_net_(reg_net, {k: v.detach() for k, v in raw_model.named_parameters()})
                reg_matches_infer = peg_helper is None

            # Keep active PFSP opponent sticky for `pfsp_switch_every` updates so >85% of games
            # finish against the same opponent without mid-game hot-swap contamination.
            if frozen_opp_active:
                active_entry = None
                opp_idx = -1
            elif pfsp_mgr is not None:
                active_entry = None
                active_ids = pfsp_mgr.refresh(
                    pfsp_pool,
                    py_rng,
                    update_idx=upd,
                    start_update=start_update,
                    exploiter_ratio=cfg.exploiter_ratio,
                    use_focus=use_focus,
                )
                opp_idx = active_ids[0] if active_ids else None
            else:
                active_entry = pfsp_pool.find_by_id(active_opp_id) if active_opp_id is not None else None
                switch_due = (
                    active_entry is None
                    or (upd - start_update) % max(1, cfg.pfsp_switch_every) == 0
                )
                if not pfsp_pool.is_empty() and switch_due:
                    sampled_idx = pfsp_pool.sample_opponent(py_rng, cfg.exploiter_ratio, use_focus)
                    if sampled_idx is not None:
                        active_entry = pfsp_pool.get(sampled_idx)
                        active_opp_id = active_entry.entry_id
                        copy_state_into_net_(opp_net, active_entry.cpu_state)
                opp_idx = active_opp_id

            ep_done_cnt = 0
            ep_rounds_sum = 0
            ep_focus_cnt = 0
            ep_focus_wins = 0.0
            ep_pfsp_cnt = 0
            ep_pfsp_wins = 0.0
            ep_pfsp_f_cnt = 0
            ep_pfsp_f_wins = 0.0
            ep_pfsp_done_envs: list[int] = []
            ep_pfsp_done_scores: list[float] = []
            ep_pfsp_done_focus: list[bool] = []
            ep_sp_s0_done = 0
            ep_sp_s0_wins = 0
            ep_round_bins = [0, 0, 0, 0]
            ep_draws_cnt = 0

            # ---- 1. Rollout (true 2-half double-buffered pinned CPU<->GPU ping-pong) ----
            t_roll0 = time.perf_counter()
            sl_a = slice(0, half)
            sl_b = slice(half, n)

            def _make_opp_mask(buf: dict[str, torch.Tensor], dst_gpu: torch.Tensor, cur_opp_idx: int | None, offset: int = 0):
                lim = dst_gpu.shape[0]
                if cur_opp_idx is None or lim == 0:
                    return None
                na = buf["next_actors"][:lim]
                dst_gpu.copy_(na == pfsp_opp_seats_cpu[offset : offset + lim], non_blocking=use_cuda)
                return dst_gpu

            def _run_half_infer(t: int, sl: slice, om, is_half_b: bool = False):
                if copy_events is not None:
                    ev_idx = 1 if is_half_b else 0
                    if copy_pending[ev_idx]:
                        torch.cuda.current_stream(device).wait_event(copy_events[ev_idx])
                        copy_pending[ev_idx] = False
                oh_sl = gpu_opp_hand[t, sl] if gpu_opp_hand is not None else None
                md_sl = gpu_my_deck[t, sl] if gpu_my_deck is not None else None
                mpb_sl = gpu_my_pile_bag[t, sl] if gpu_my_pile_bag is not None else None
                opb_sl = gpu_opp_played_bag[t, sl] if gpu_opp_played_bag is not None else None
                if pfsp_mgr is not None and om is not None:
                    obs_sl = gpu_obs[t, sl]
                    tok_sl = gpu_tok[t, sl]
                    eq_sl = gpu_eq[t, sl]
                    priv_sl = gpu_priv[t, sl]
                    msk_sl = gpu_mask[t, sl]
                    sl_base = sl.start or 0
                    sl_end = sl_base + int(om.shape[0])
                    if use_lethal_mine:
                        assert md_sl is not None
                        if gpu_old_lp is None:
                            assert rollout_infer_lethal is not None
                            acts, clp, v, pw, argmax_out = rollout_infer_lethal(
                                obs_sl, tok_sl, eq_sl, priv_sl, msk_sl, oh_sl, md_sl
                            )
                        else:
                            assert rollout_infer_lethal_save_old is not None
                            acts, clp, v, pw, argmax_out, old_lp_s = rollout_infer_lethal_save_old(
                                obs_sl, tok_sl, eq_sl, priv_sl, msk_sl, oh_sl, md_sl
                            )
                            gpu_old_lp[t, sl].copy_(old_lp_s)
                        acts = acts.clone()
                        clp = clp.clone()
                        argmax_out = argmax_out.clone()
                    else:
                        if gpu_old_lp is None:
                            acts, clp, v, pw = rollout_infer(
                                obs_sl, tok_sl, eq_sl, priv_sl, msk_sl, oh_sl, md_sl, mpb_sl, opb_sl
                            )
                        else:
                            acts, clp, v, pw, old_lp_s = rollout_infer_save_old(
                                obs_sl, tok_sl, eq_sl, priv_sl, msk_sl, oh_sl, md_sl, mpb_sl, opb_sl
                            )
                            gpu_old_lp[t, sl].copy_(old_lp_s)
                        acts = acts.clone()
                        clp = clp.clone()
                        argmax_out = None

                    def _infer_slot_slice(
                        slot_net,
                        s_start: int,
                        s_end: int,
                        _obs_sl=obs_sl,
                        _tok_sl=tok_sl,
                        _eq_sl=eq_sl,
                        _msk_sl=msk_sl,
                        _md_sl=md_sl,
                        _mpb_sl=mpb_sl,
                        _opb_sl=opb_sl,
                        _om=om,
                        _acts=acts,
                        _clp=clp,
                        _argmax_out=argmax_out,
                        _sl_base=sl_base,
                        _sl_end=sl_end,
                    ):
                        ov_start = max(s_start, _sl_base)
                        ov_end = min(s_end, _sl_end)
                        if ov_end <= ov_start:
                            return
                        lo = ov_start - _sl_base
                        hi = ov_end - _sl_base
                        with torch.no_grad(), torch.amp.autocast(
                            "cuda", dtype=amp_dtype, enabled=use_infer_amp
                        ):
                            if isinstance(slot_net, RetaimNetV12):
                                lp_o, _ = slot_net.forward_policy(
                                    _obs_sl[lo:hi],
                                    _tok_sl[lo:hi],
                                    _eq_sl[lo:hi],
                                    _msk_sl[lo:hi],
                                    my_pile_bag_ids=_mpb_sl[lo:hi] if _mpb_sl is not None else None,
                                    opp_played_bag_ids=_opb_sl[lo:hi] if _opb_sl is not None else None,
                                )
                            elif _md_sl is not None and isinstance(slot_net, RetaimNetV9):
                                lp_o, _ = slot_net.forward_policy(
                                    _obs_sl[lo:hi],
                                    _tok_sl[lo:hi],
                                    _eq_sl[lo:hi],
                                    _msk_sl[lo:hi],
                                    my_deck_ids=_md_sl[lo:hi],
                                )
                            else:
                                lp_o, _ = slot_net.forward_policy(
                                    _obs_sl[lo:hi],
                                    _tok_sl[lo:hi],
                                    _eq_sl[lo:hi],
                                    _msk_sl[lo:hi],
                                )
                            acts_o, clp_o = _sample_gumbel_argmax(lp_o)
                        om_sub = _om[lo:hi]
                        _acts[lo:hi] = torch.where(om_sub, acts_o, _acts[lo:hi])
                        _clp[lo:hi] = torch.where(om_sub, clp_o, _clp[lo:hi])
                        if _argmax_out is not None:
                            _argmax_out[lo:hi] = torch.where(
                                om_sub,
                                torch.full_like(_argmax_out[lo:hi], -1),
                                _argmax_out[lo:hi],
                            )
                        return

                    pfsp_mgr.run_shadow_infer_by_slice(_infer_slot_slice)
                    if use_lethal_mine and argmax_out is not None:
                        dst_buf = buf_b if is_half_b else buf_a
                        dst_buf["argmax_in"].copy_(argmax_out, non_blocking=use_cuda)
                    return acts, clp, v, pw
                if use_lethal_mine:
                    assert md_sl is not None
                    if gpu_old_lp is None:
                        if om is None:
                            assert rollout_infer_lethal is not None
                            acts, clp, v, pw, argmax_out = rollout_infer_lethal(
                                gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], oh_sl, md_sl
                            )
                        else:
                            fn_l = rollout_infer_lethal_pfsp_b if is_half_b else rollout_infer_lethal_pfsp
                            assert fn_l is not None
                            acts, clp, v, pw, argmax_out = fn_l(
                                gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], om, oh_sl, md_sl
                            )
                    else:
                        if om is None:
                            assert rollout_infer_lethal_save_old is not None
                            acts, clp, v, pw, argmax_out, old_lp_s = rollout_infer_lethal_save_old(
                                gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], oh_sl, md_sl
                            )
                        else:
                            fn_lo = rollout_infer_lethal_pfsp_save_old_b if is_half_b else rollout_infer_lethal_pfsp_save_old
                            assert fn_lo is not None
                            acts, clp, v, pw, argmax_out, old_lp_s = fn_lo(
                                gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], om, oh_sl, md_sl
                            )
                        gpu_old_lp[t, sl].copy_(old_lp_s)
                    dst_buf = buf_b if is_half_b else buf_a
                    dst_buf["argmax_in"].copy_(argmax_out, non_blocking=use_cuda)
                    return acts, clp, v, pw
                if gpu_old_lp is None:
                    if om is None:
                        return rollout_infer(
                            gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], oh_sl, md_sl, mpb_sl, opb_sl
                        )
                    fn = rollout_infer_pfsp_b if is_half_b else rollout_infer_pfsp
                    return fn(
                        gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], om, oh_sl, md_sl, mpb_sl, opb_sl
                    )
                if om is None:
                    acts, clp, v, pw, old_lp_s = rollout_infer_save_old(
                        gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], oh_sl, md_sl, mpb_sl, opb_sl
                    )
                else:
                    fn_old = rollout_infer_pfsp_save_old_b if is_half_b else rollout_infer_pfsp_save_old
                    acts, clp, v, pw, old_lp_s = fn_old(
                        gpu_obs[t, sl], gpu_tok[t, sl], gpu_eq[t, sl], gpu_priv[t, sl], gpu_mask[t, sl], om, oh_sl, md_sl, mpb_sl, opb_sl
                    )
                gpu_old_lp[t, sl].copy_(old_lp_s)
                return acts, clp, v, pw

            if use_ping_pong:
                assert executor is not None
                _copy_obs_to_gpu(0, sl_a, buf_a, opp_idx)
                _store_step_meta(0, sl_a, buf_a, opp_idx)
                fut_b = None
                for t in range(t_steps):
                    mark_step()
                    om_a = _make_opp_mask(buf_a, opp_mask_a, opp_idx)
                    act_a, lp_a, v_a, pw_a = _run_half_infer(t, sl_a, om_a)
                    gpu_act[t, sl_a].copy_(act_a)
                    gpu_logp[t, sl_a].copy_(lp_a)
                    gpu_val[t, sl_a].copy_(v_a)
                    gpu_pwin[t, sl_a].copy_(pw_a)
                    buf_a["actions_in"].copy_(act_a, non_blocking=False)

                    # Kick off Rust stepping half A while finishing prior half B & inferring half B
                    if use_lethal_mine:
                        fut_a = executor.submit(
                            env.step_range_into_ptrs_with_argmax,
                            0, half, buf_a["actions_in"].data_ptr(), False, ptrs_a,
                            buf_a["argmax_in"].data_ptr(), False,
                        )
                    else:
                        fut_a = executor.submit(
                            env.step_range_into_ptrs, 0, half, buf_a["actions_in"].data_ptr(), False, ptrs_a
                        )
                    if fut_b is not None:
                        fut_b.result()
                        dc, rs, fw, fc, pc, pw, pfc, pfw, s0d, s0w, rb, drw = _record_done_meta(t - 1, sl_b, buf_b, opp_idx)
                        ep_done_cnt += dc
                        ep_rounds_sum += rs
                        ep_focus_wins += fw
                        ep_focus_cnt += fc
                        ep_pfsp_cnt += pc
                        ep_pfsp_wins += pw
                        ep_pfsp_f_cnt += pfc
                        ep_pfsp_f_wins += pfw
                        ep_sp_s0_done += s0d
                        ep_sp_s0_wins += s0w
                        ep_draws_cnt += drw
                        for bi in range(4):
                            ep_round_bins[bi] += rb[bi]
                    _copy_obs_to_gpu(t, sl_b, buf_b, opp_idx)
                    _store_step_meta(t, sl_b, buf_b, opp_idx)
                    mark_step()
                    om_b = _make_opp_mask(buf_b, opp_mask_b, opp_idx, offset=half) if pfsp_b_lim > 0 else None
                    act_b, lp_b, v_b, pw_b = _run_half_infer(t, sl_b, om_b, is_half_b=True)
                    gpu_act[t, sl_b].copy_(act_b)
                    gpu_logp[t, sl_b].copy_(lp_b)
                    gpu_val[t, sl_b].copy_(v_b)
                    gpu_pwin[t, sl_b].copy_(pw_b)
                    buf_b["actions_in"].copy_(act_b, non_blocking=False)

                    # Overlap half B Rust stepping with half A copy/next-step inference!
                    if use_lethal_mine:
                        fut_b = executor.submit(
                            env.step_range_into_ptrs_with_argmax,
                            half, n, buf_b["actions_in"].data_ptr(), False, ptrs_b,
                            buf_b["argmax_in"].data_ptr(), False,
                        )
                    else:
                        fut_b = executor.submit(
                            env.step_range_into_ptrs, half, n, buf_b["actions_in"].data_ptr(), False, ptrs_b
                        )
                    fut_a.result()
                    dc, rs, fw, fc, pc, pw, pfc, pfw, s0d, s0w, rb, drw = _record_done_meta(t, sl_a, buf_a, opp_idx)
                    ep_done_cnt += dc
                    ep_rounds_sum += rs
                    ep_focus_wins += fw
                    ep_focus_cnt += fc
                    ep_pfsp_cnt += pc
                    ep_pfsp_wins += pw
                    ep_pfsp_f_cnt += pfc
                    ep_pfsp_f_wins += pfw
                    ep_sp_s0_done += s0d
                    ep_sp_s0_wins += s0w
                    ep_draws_cnt += drw
                    for bi in range(4):
                        ep_round_bins[bi] += rb[bi]
                    if t + 1 < t_steps:
                        _copy_obs_to_gpu(t + 1, sl_a, buf_a, opp_idx)
                        _store_step_meta(t + 1, sl_a, buf_a, opp_idx)
                if fut_b is not None:
                    fut_b.result()
                    dc, rs, fw, fc, pc, pw, pfc, pfw, s0d, s0w, rb, drw = _record_done_meta(t_steps - 1, sl_b, buf_b, opp_idx)
                    ep_done_cnt += dc
                    ep_rounds_sum += rs
                    ep_focus_wins += fw
                    ep_focus_cnt += fc
                    ep_pfsp_cnt += pc
                    ep_pfsp_wins += pw
                    ep_pfsp_f_cnt += pfc
                    ep_pfsp_f_wins += pfw
                    ep_sp_s0_done += s0d
                    ep_sp_s0_wins += s0w
                    ep_draws_cnt += drw
                    for bi in range(4):
                        ep_round_bins[bi] += rb[bi]
            else:
                for t in range(t_steps):
                    _copy_obs_to_gpu(t, sl_a, buf_a, opp_idx)
                    _store_step_meta(t, sl_a, buf_a, opp_idx)
                    om_a = _make_opp_mask(buf_a, opp_mask_a, opp_idx)
                    act_a, lp_a, v_a, pw_a = _run_half_infer(t, sl_a, om_a)
                    gpu_act[t, sl_a].copy_(act_a)
                    gpu_logp[t, sl_a].copy_(lp_a)
                    gpu_val[t, sl_a].copy_(v_a)
                    gpu_pwin[t, sl_a].copy_(pw_a)
                    buf_a["actions_in"].copy_(act_a)
                    if use_lethal_mine:
                        env.step_range_into_ptrs_with_argmax(
                            0, n, buf_a["actions_in"].data_ptr(), False, ptrs_a,
                            buf_a["argmax_in"].data_ptr(), False,
                        )
                    else:
                        env.step_range_into_ptrs(0, n, buf_a["actions_in"].data_ptr(), False, ptrs_a)
                    dc, rs, fw, fc, pc, pw, pfc, pfw, s0d, s0w, rb, drw = _record_done_meta(t, sl_a, buf_a, opp_idx)
                    ep_done_cnt += dc
                    ep_rounds_sum += rs
                    ep_focus_wins += fw
                    ep_focus_cnt += fc
                    ep_pfsp_cnt += pc
                    ep_pfsp_wins += pw
                    ep_pfsp_f_cnt += pfc
                    ep_pfsp_f_wins += pfw
                    ep_sp_s0_done += s0d
                    ep_sp_s0_wins += s0w
                    ep_draws_cnt += drw
                    for bi in range(4):
                        ep_round_bins[bi] += rb[bi]

            if pfsp_mgr is not None and ep_pfsp_done_envs:
                pfsp_mgr.record_env_outcomes(
                    pfsp_pool, ep_pfsp_done_envs, ep_pfsp_done_scores, ep_pfsp_done_focus
                )
            elif active_entry is not None and ep_pfsp_cnt > 0:
                active_entry.record_batch(
                    ep_pfsp_cnt, ep_pfsp_wins, ep_pfsp_f_cnt, ep_pfsp_f_wins
                )

            # Copy scalar rollout stats to CPU once (single async sync per update!)
            h_logp.copy_(gpu_logp, non_blocking=use_cuda)
            h_val.copy_(gpu_val, non_blocking=use_cuda)
            h_pwin.copy_(gpu_pwin, non_blocking=use_cuda)

            # Bootstrap values for terminal next state (`buf_a` / `buf_b`)
            mark_step()
            oh_boot_a = (
                buf_a["opp_hand"].to(device, non_blocking=use_cuda)
                if cfg.use_critic_opp_hand
                else None
            )
            md_boot_a = (
                buf_a["my_deck"].to(device, non_blocking=use_cuda)
                if is_v9
                else None
            )
            mpb_boot_a = (
                buf_a["my_pile_bag"].to(device, non_blocking=use_cuda)
                if is_v12
                else None
            )
            opb_boot_a = (
                buf_a["opp_played_bag"].to(device, non_blocking=use_cuda)
                if is_v12
                else None
            )
            nv_a, npw_a = boot_fn(
                buf_a["obs"].to(device, non_blocking=use_cuda),
                buf_a["tok"].to(device, non_blocking=use_cuda),
                buf_a["eq"].to(device, non_blocking=use_cuda),
                buf_a["priv"].to(device, non_blocking=use_cuda),
                oh_boot_a,
                md_boot_a,
                mpb_boot_a,
                opb_boot_a,
            )
            nv_a = nv_a.clone()
            npw_a = npw_a.clone()
            h_boot_actor[sl_a].copy_(buf_a["next_actors"])
            h_boot_round[sl_a].copy_(buf_a["cur_rounds"])
            h_boot_hp[sl_a].copy_(buf_a["cur_hp_diff"])
            h_boot_alive[sl_a].copy_(buf_a["cur_alive"])
            if use_ping_pong:
                mark_step()
                oh_boot_b = (
                    buf_b["opp_hand"].to(device, non_blocking=use_cuda)
                    if cfg.use_critic_opp_hand
                    else None
                )
                md_boot_b = (
                    buf_b["my_deck"].to(device, non_blocking=use_cuda)
                    if is_v9
                    else None
                )
                mpb_boot_b = (
                    buf_b["my_pile_bag"].to(device, non_blocking=use_cuda)
                    if is_v12
                    else None
                )
                opb_boot_b = (
                    buf_b["opp_played_bag"].to(device, non_blocking=use_cuda)
                    if is_v12
                    else None
                )
                nv_b, npw_b = boot_fn(
                    buf_b["obs"].to(device, non_blocking=use_cuda),
                    buf_b["tok"].to(device, non_blocking=use_cuda),
                    buf_b["eq"].to(device, non_blocking=use_cuda),
                    buf_b["priv"].to(device, non_blocking=use_cuda),
                    oh_boot_b,
                    md_boot_b,
                    mpb_boot_b,
                    opb_boot_b,
                )
                nv_b = nv_b.clone()
                npw_b = npw_b.clone()
                h_boot_actor[sl_b].copy_(buf_b["next_actors"])
                h_boot_round[sl_b].copy_(buf_b["cur_rounds"])
                h_boot_hp[sl_b].copy_(buf_b["cur_hp_diff"])
                h_boot_alive[sl_b].copy_(buf_b["cur_alive"])
                next_vals_cpu = torch.cat((nv_a, nv_b), dim=0).cpu().contiguous()
                next_pwins_cpu = torch.cat((npw_a, npw_b), dim=0).cpu().contiguous()
            else:
                next_vals_cpu = nv_a.cpu().contiguous()
                next_pwins_cpu = npw_a.cpu().contiguous()

            if copy_events is not None:
                cur_s = torch.cuda.current_stream(device)
                for ev_i in (0, 1):
                    if copy_pending[ev_i]:
                        cur_s.wait_event(copy_events[ev_i])
                        copy_pending[ev_i] = False
            if roll_done_ev is not None:
                roll_done_ev.record(torch.cuda.current_stream(device))
            prof_roll_ms = (time.perf_counter() - t_roll0) * 1000.0

            # Start 1u-fresh idle-CPU 9-ply lethal mining overlapped with GPU PPO!
            lethal_fut = None
            lethal_stats: dict[str, int] = {"candidates_seen": 0, "mined_total": 0, "written": 0}
            if use_lethal_mine:
                assert (
                    lm_obs is not None
                    and lm_tok is not None
                    and lm_eq is not None
                    and lm_mask is not None
                    and lm_tgt is not None
                    and lm_md is not None
                )
                if lethal_executor is not None:
                    lethal_fut = lethal_executor.submit(
                        _mine_lethal_into_buffers,
                        env,
                        lm_cap,
                        lm_obs,
                        lm_tok,
                        lm_eq,
                        lm_mask,
                        lm_tgt,
                        lm_md,
                    )
                else:
                    lethal_stats = _mine_lethal_into_buffers(
                        env,
                        lm_cap,
                        lm_obs,
                        lm_tok,
                        lm_eq,
                        lm_mask,
                        lm_tgt,
                        lm_md,
                    )

            # Flat views on GPU (zero copy!)
            all_obs = gpu_obs.view(batch_total, obs_dim)
            all_tok = gpu_tok.view(batch_total, tok_dim)
            all_eq = gpu_eq.view(batch_total, CHAR_EQUIP_SLOTS)
            all_md = gpu_my_deck.view(batch_total, MY_DECK_SLOTS) if gpu_my_deck is not None else None
            all_mpb = (
                gpu_my_pile_bag.view(batch_total, V12_MY_PILE_BAG_SLOTS)
                if gpu_my_pile_bag is not None
                else None
            )
            all_opb = (
                gpu_opp_played_bag.view(batch_total, V12_OPP_PLAYED_BAG_SLOTS)
                if gpu_opp_played_bag is not None
                else None
            )
            all_oh = gpu_opp_hand.view(batch_total, OPP_HAND_SLOTS) if gpu_opp_hand is not None else None
            all_priv = gpu_priv.view(batch_total, priv_dim)
            all_mask = gpu_mask.view(batch_total, ACTION_SPACE_SIZE)
            all_act = gpu_act.view(batch_total)
            if gpu_nrs is not None and h_nrs_cpu is not None:
                nrs_tgt_cpu = _compute_next_round_nrs_targets(h_nrs_cpu, h_cur_round, h_done)
                gpu_nrs.copy_(nrs_tgt_cpu, non_blocking=use_cuda)
            all_nrs = gpu_nrs.view(batch_total) if gpu_nrs is not None else None
            all_act_ids = h_actor.view(batch_total).to(device, non_blocking=use_cuda) if is_v9 else None

            # ---- 2. Frozen R-NaD Reference Policy & Reward Transform (MUST run BEFORE GAE!) ----
            t_rnad0 = time.perf_counter()
            if gpu_reg_lp is not None and gpu_old_lp is not None:
                if reg_matches_infer:
                    # `reg_net == infer_net` -> `k_t == 0` everywhere; skip redundant forward!
                    gpu_reg_lp.copy_(gpu_old_lp.view(batch_total, ACTION_SPACE_SIZE))
                else:
                    skip_pfsp = opp_idx is not None and pfsp_envs_total > 0
                    sp_start = pfsp_envs_total if skip_pfsp else 0
                    sp_n = n - sp_start
                    reg_3d = gpu_reg_lp.view(t_steps, n, ACTION_SPACE_SIZE)
                    if skip_pfsp:
                        reg_3d[:, :sp_start, :].zero_()
                    if sp_n > 0:
                        sp_total = t_steps * sp_n
                        chunk = cfg.minibatch_size
                        kt_all = torch.empty((sp_total,), device=device, dtype=torch.float32)

                        def _fill_sp_chunk(
                            src: torch.Tensor,
                            dst: torch.Tensor,
                            start_i: int,
                            end_i: int,
                            _sp_start: int = sp_start,
                            _sp_n: int = sp_n,
                        ) -> None:
                            pos = start_i
                            out_off = 0
                            while pos < end_i:
                                t_i = pos // _sp_n
                                c_i = pos % _sp_n
                                take_i = min(_sp_n - c_i, end_i - pos)
                                dst[out_off : out_off + take_i].copy_(
                                    src[t_i, _sp_start + c_i : _sp_start + c_i + take_i]
                                )
                                pos += take_i
                                out_off += take_i

                        def _scatter_sp_chunk(
                            src_f: torch.Tensor,
                            dst_3d: torch.Tensor,
                            start_i: int,
                            end_i: int,
                            _sp_start: int = sp_start,
                            _sp_n: int = sp_n,
                        ) -> None:
                            pos = start_i
                            in_off = 0
                            while pos < end_i:
                                t_i = pos // _sp_n
                                c_i = pos % _sp_n
                                take_i = min(_sp_n - c_i, end_i - pos)
                                dst_3d[t_i, _sp_start + c_i : _sp_start + c_i + take_i].copy_(
                                    src_f[in_off : in_off + take_i]
                                )
                                pos += take_i
                                in_off += take_i

                        rnad_ctx = torch.cuda.stream(rnad_stream) if rnad_stream is not None else nullcontext()
                        if rnad_stream is not None and roll_done_ev is not None:
                            rnad_stream.wait_event(roll_done_ev)
                        with rnad_ctx:
                            if skip_pfsp:
                                # Chunk-sized reusable staging buffers eliminate the ~1.2 GiB
                                # non-contiguous `[:, sp_start:, :].reshape()` full-rollout copy!
                                st_sz = min(chunk, sp_total)
                                obs_c_buf = torch.empty((st_sz, obs_dim), device=device, dtype=obs_gpu_dtype)
                                tok_c_buf = torch.empty((st_sz, tok_dim), device=device, dtype=torch.int32)
                                eq_c_buf = torch.empty((st_sz, CHAR_EQUIP_SLOTS), device=device, dtype=torch.int32)
                                msk_c_buf = torch.empty((st_sz, ACTION_SPACE_SIZE), device=device, dtype=torch.float32)
                                md_c_buf = (
                                    torch.empty((st_sz, MY_DECK_SLOTS), device=device, dtype=torch.int32)
                                    if gpu_my_deck is not None
                                    else None
                                )
                                mpb_c_buf = (
                                    torch.empty((st_sz, V12_MY_PILE_BAG_SLOTS), device=device, dtype=torch.int32)
                                    if gpu_my_pile_bag is not None
                                    else None
                                )
                                opb_c_buf = (
                                    torch.empty((st_sz, V12_OPP_PLAYED_BAG_SLOTS), device=device, dtype=torch.int32)
                                    if gpu_opp_played_bag is not None
                                    else None
                                )
                                old_c_buf = torch.empty((st_sz, ACTION_SPACE_SIZE), device=device, dtype=reg_gpu_dtype)
                                for start in range(0, sp_total, chunk):
                                    end = min(start + chunk, sp_total)
                                    c_len = end - start
                                    _fill_sp_chunk(gpu_obs, obs_c_buf, start, end)
                                    _fill_sp_chunk(gpu_tok, tok_c_buf, start, end)
                                    _fill_sp_chunk(gpu_eq, eq_c_buf, start, end)
                                    _fill_sp_chunk(gpu_mask, msk_c_buf, start, end)
                                    _fill_sp_chunk(gpu_old_lp, old_c_buf, start, end)
                                    if md_c_buf is not None and gpu_my_deck is not None:
                                        _fill_sp_chunk(gpu_my_deck, md_c_buf, start, end)
                                    if mpb_c_buf is not None and gpu_my_pile_bag is not None:
                                        _fill_sp_chunk(gpu_my_pile_bag, mpb_c_buf, start, end)
                                    if opb_c_buf is not None and gpu_opp_played_bag is not None:
                                        _fill_sp_chunk(gpu_opp_played_bag, opb_c_buf, start, end)
                                    o_c = obs_c_buf[:c_len]
                                    t_c = tok_c_buf[:c_len]
                                    e_c = eq_c_buf[:c_len]
                                    m_c = msk_c_buf[:c_len]
                                    md_c = md_c_buf[:c_len] if md_c_buf is not None else None
                                    mpb_c = mpb_c_buf[:c_len] if mpb_c_buf is not None else None
                                    opb_c = opb_c_buf[:c_len] if opb_c_buf is not None else None
                                    old_c = old_c_buf[:c_len]
                                    if c_len == chunk:
                                        mark_step()
                                        reg_lp_c = rnad_chunk(o_c, t_c, e_c, m_c, md_c, mpb_c, opb_c)
                                    else:
                                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
                                            if is_v12:
                                                reg_lp_c, _ = reg_net.forward_policy(
                                                    o_c, t_c, e_c, m_c, my_pile_bag_ids=mpb_c, opp_played_bag_ids=opb_c
                                                )
                                            elif md_c is not None:
                                                reg_lp_c, _ = reg_net.forward_policy(
                                                    o_c, t_c, e_c, m_c, my_deck_ids=md_c
                                                )
                                            else:
                                                reg_lp_c, _ = reg_net.forward_policy(o_c, t_c, e_c, m_c)
                                    reg_f32 = torch.where(m_c > 0.5, reg_lp_c.float(), 0.0)
                                    old_f32 = torch.where(m_c > 0.5, old_c.float(), 0.0)
                                    probs_old = torch.exp(old_f32) * m_c
                                    kt_all[start:end] = (probs_old * (old_f32 - reg_f32)).sum(dim=1)
                                    _scatter_sp_chunk(reg_f32.to(reg_gpu_dtype), reg_3d, start, end)
                            else:
                                # Zero-copy contiguous views when `sp_start == 0`!
                                obs_sp = gpu_obs.view(batch_total, obs_dim)
                                tok_sp = gpu_tok.view(batch_total, tok_dim)
                                eq_sp = gpu_eq.view(batch_total, CHAR_EQUIP_SLOTS)
                                msk_sp = gpu_mask.view(batch_total, ACTION_SPACE_SIZE)
                                md_sp = gpu_my_deck.view(batch_total, MY_DECK_SLOTS) if gpu_my_deck is not None else None
                                mpb_sp = (
                                    gpu_my_pile_bag.view(batch_total, V12_MY_PILE_BAG_SLOTS)
                                    if gpu_my_pile_bag is not None
                                    else None
                                )
                                opb_sp = (
                                    gpu_opp_played_bag.view(batch_total, V12_OPP_PLAYED_BAG_SLOTS)
                                    if gpu_opp_played_bag is not None
                                    else None
                                )
                                old_sp = gpu_old_lp.view(batch_total, ACTION_SPACE_SIZE)
                                reg_flat_dst = gpu_reg_lp.view(batch_total, ACTION_SPACE_SIZE)
                                for start in range(0, sp_total, chunk):
                                    end = min(start + chunk, sp_total)
                                    m_c = msk_sp[start:end]
                                    md_c = md_sp[start:end] if md_sp is not None else None
                                    mpb_c = mpb_sp[start:end] if mpb_sp is not None else None
                                    opb_c = opb_sp[start:end] if opb_sp is not None else None
                                    if end - start == chunk:
                                        mark_step()
                                        reg_lp_c = rnad_chunk(obs_sp[start:end], tok_sp[start:end], eq_sp[start:end], m_c, md_c, mpb_c, opb_c)
                                    else:
                                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_infer_amp):
                                            if is_v12:
                                                reg_lp_c, _ = reg_net.forward_policy(
                                                    obs_sp[start:end], tok_sp[start:end], eq_sp[start:end], m_c,
                                                    my_pile_bag_ids=mpb_c, opp_played_bag_ids=opb_c,
                                                )
                                            elif md_c is not None:
                                                reg_lp_c, _ = reg_net.forward_policy(
                                                    obs_sp[start:end], tok_sp[start:end], eq_sp[start:end], m_c, my_deck_ids=md_c
                                                )
                                            else:
                                                reg_lp_c, _ = reg_net.forward_policy(
                                                    obs_sp[start:end], tok_sp[start:end], eq_sp[start:end], m_c
                                                )
                                    reg_f32 = torch.where(m_c > 0.5, reg_lp_c.float(), 0.0)
                                    old_f32 = torch.where(m_c > 0.5, old_sp[start:end].float(), 0.0)
                                    probs_old = torch.exp(old_f32) * m_c
                                    kt_all[start:end] = (probs_old * (old_f32 - reg_f32)).sum(dim=1)
                                    reg_flat_dst[start:end].copy_(reg_f32.to(reg_gpu_dtype))
                            if rnad_stream is not None and rnad_done_ev is not None:
                                rnad_done_ev.record(rnad_stream)
                        if rnad_stream is not None and rnad_done_ev is not None:
                            torch.cuda.current_stream(device).wait_event(rnad_done_ev)
                        kt_cpu = kt_all.view(t_steps, sp_n).cpu()
                        kt_clean = torch.where(torch.isfinite(kt_cpu), kt_cpu.clamp(0.0, 20.0), torch.zeros_like(kt_cpu))
                        h_rew[:, sp_start:].sub_(cur_rnad_eta * kt_clean)
            if cfg.profile and use_cuda and rnad_done_ev is not None:
                rnad_done_ev.synchronize()
            prof_rnad_ms = (time.perf_counter() - t_rnad0) * 1000.0

            # ---- 3. Exact Rust GAE / EOR / HL-Gauss Targets ----
            t_gae0 = time.perf_counter()
            gae_sum = native.compute_gae_eor_hl_targets_ptrs(
                n,
                t_steps,
                cfg.gamma,
                cfg.gae_lambda,
                ema_adv_std,
                h_val.data_ptr(),
                h_pwin.data_ptr(),
                h_logp.data_ptr(),
                h_rew.data_ptr(),
                h_done.data_ptr(),
                h_win.data_ptr(),
                h_actor.data_ptr(),
                h_lm.data_ptr(),
                h_sp.data_ptr(),
                h_cur_round.data_ptr(),
                h_cur_hp.data_ptr(),
                h_cur_alive.data_ptr(),
                h_fin_hp.data_ptr(),
                h_fin_alive.data_ptr(),
                next_vals_cpu.data_ptr(),
                next_pwins_cpu.data_ptr(),
                h_boot_actor.data_ptr(),
                h_boot_round.data_ptr(),
                h_boot_hp.data_ptr(),
                h_boot_alive.data_ptr(),
                h_packed_tgt.data_ptr(),
                h_hl_tgt.data_ptr(),
                h_aux_ko.data_ptr(),
                h_aux_surv.data_ptr(),
                cfg.mg_gae,
                cfg.mg_lambda_coarse,
                cfg.mg_lambda_fine,
                cfg.stratify_adv_by_sp,
            )
            ema_adv_std = float(gae_sum["ema_adv_std"])
            adv_scale = float(gae_sum["adv_scale"])
            pwin_brier = float(gae_sum["pwin_brier"])
            adv_std_raw = float(gae_sum["adv_std"])
            lambda_kl = cur_rnad_eta / adv_scale
            kl_to_ent_ratio = lambda_kl / max(cur_ent_coef, 1e-8)
            hp_shaping_eff = cfg.hp_shaping * shape_scale
            prof_gae_ms = (time.perf_counter() - t_gae0) * 1000.0

            all_tgt = h_packed_tgt.to(device, non_blocking=use_cuda)
            all_hl = h_hl_tgt.to(device, non_blocking=use_cuda)
            all_ko = h_aux_ko.to(device, non_blocking=use_cuda)
            all_surv = h_aux_surv.to(device, non_blocking=use_cuda)
            all_mc_grounded: torch.Tensor | None = None
            def_ready_batch: dict[str, torch.Tensor] | None = None
            def_stats: dict[str, int] = {
                "in_grounded": 0,
                "deferred_drained": 0,
                "pending_steps": 0,
                "ready_steps": 0,
                "dropped_pending_steps": 0,
                "dropped_ready_steps": 0,
            }
            def_mc_weight = 0.0
            if deferred_buf is not None:
                def_keep_mask = h_sp if cfg.sp_only_value_loss else h_lm
                def_valid_env_mask = def_keep_mask if cfg.sp_only_value_loss else torch.ones_like(h_lm)
                if isinstance(deferred_buf, GpuDeferredMcBuffer):
                    def_keep_g = def_keep_mask.to(device, non_blocking=use_cuda)
                    def_valid_g = (
                        def_keep_g
                        if cfg.sp_only_value_loss
                        else torch.ones((t_steps, n), dtype=torch.float32, device=device)
                    )
                    gpu_mask_def = (gpu_mask > 0.5) if cfg.ppg_deferred_anchor else None
                    mcg_dev, def_ready_batch, def_stats = deferred_buf.ingest_rollout(
                        gpu_obs,
                        gpu_tok,
                        gpu_eq,
                        gpu_priv,
                        h_actor.to(device, non_blocking=use_cuda),
                        def_keep_g,
                        h_done.to(device, non_blocking=use_cuda),
                        h_win.to(device, non_blocking=use_cuda),
                        valid_env_mask=def_valid_g,
                        my_deck=gpu_my_deck,
                        opp_hand=gpu_opp_hand,
                        mask=gpu_mask_def,
                        my_pile_bag=gpu_my_pile_bag,
                        opp_played_bag=gpu_opp_played_bag,
                    )
                    all_mc_grounded = mcg_dev.view(batch_total)
                else:
                    assert h_obs_def is not None and h_tok_def is not None and h_eq_def is not None and h_priv_def is not None
                    mcg_cpu, def_ready_batch, def_stats = deferred_buf.ingest_rollout(
                        h_obs_def,
                        h_tok_def,
                        h_eq_def,
                        h_priv_def,
                        h_actor,
                        def_keep_mask,
                        h_done,
                        h_win,
                        valid_env_mask=def_valid_env_mask,
                        my_deck=h_md_def,
                        opp_hand=h_oh_def,
                        mask=h_mask_def,
                        my_pile_bag=h_mpb_def,
                        opp_played_bag=h_opb_def,
                    )
                    all_mc_grounded = mcg_cpu.view(batch_total).to(device, non_blocking=use_cuda)
                if def_stats["dropped_pending_steps"] > 0 or def_stats["dropped_ready_steps"] > 0:
                    print(
                        f"[warn] upd={update} deferred_mc dropped "
                        f"pending={def_stats['dropped_pending_steps']} "
                        f"ready={def_stats['dropped_ready_steps']} "
                        f"(total pending={deferred_buf.dropped_pending_steps} "
                        f"ready={deferred_buf.dropped_ready_steps})"
                    )
                n_in = def_stats["in_grounded"]
                n_def = def_stats["deferred_drained"]
                tot_mc = max(1, n_in + n_def)
                in_mc_weight_t.fill_(float(n_in) / float(tot_mc))
                def_mc_weight = float(n_def) / float(tot_mc)
                def_mc_weight_t.fill_(def_mc_weight)
            else:
                in_mc_weight_t.fill_(1.0)
                def_mc_weight_t.zero_()
            all_downside: torch.Tensor | None = (
                _compute_hji_downside_targets(
                    gpu_val,
                    all_tgt[:, 3].view(t_steps, n),
                    h_actor.to(device, non_blocking=use_cuda),
                    h_done.to(device, non_blocking=use_cuda) != 0,
                )
                if cfg.arch == "v7"
                else None
            )

            # ---- 4. PPO + R-NaD + HL-Gauss + EOR + Belief Optimization ----
            t_opt0 = time.perf_counter()
            ent_c_t.fill_(cur_ent_coef)
            lam_kl_t.fill_(lambda_kl)
            metrics_acc = torch.zeros((14,), device=device, dtype=torch.float32)
            gnorm_acc = torch.zeros((), device=device, dtype=torch.float32)
            mb_count = 0
            opt_step_count = 0
            upd_nan_skips = 0
            epochs_run = 0
            early_stopped = False
            all_old_lp = gpu_old_lp.view(batch_total, ACTION_SPACE_SIZE) if gpu_old_lp is not None else None
            # Steel-Man Rescue #3a: when PEG lookahead AND IMEX-RNaD are both active, feed base `theta_k`
            # log-probs (never lookahead `theta_hat_k`) into `l_IMEX` to prevent anti-damping!
            if cfg.imex_rnad and cfg.peg_beta > 0.0:
                base_lp_buf = torch.empty((batch_total, ACTION_SPACE_SIZE), device=device, dtype=reg_gpu_dtype)
                with torch.no_grad():
                    for b0 in range(0, batch_total, cfg.minibatch_size):
                        b1 = min(b0 + cfg.minibatch_size, batch_total)
                        m_b = all_mask[b0:b1]
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
                            if is_v12:
                                blp_c, _ = raw_model.forward_policy(
                                    all_obs[b0:b1], all_tok[b0:b1], all_eq[b0:b1], m_b,
                                    my_pile_bag_ids=all_mpb[b0:b1] if all_mpb is not None else None,
                                    opp_played_bag_ids=all_opb[b0:b1] if all_opb is not None else None,
                                )
                            elif all_md is not None:
                                blp_c, _ = raw_model.forward_policy(
                                    all_obs[b0:b1], all_tok[b0:b1], all_eq[b0:b1], m_b, my_deck_ids=all_md[b0:b1]
                                )
                            else:
                                blp_c, _ = raw_model.forward_policy(
                                    all_obs[b0:b1], all_tok[b0:b1], all_eq[b0:b1], m_b
                                )
                        base_lp_buf[b0:b1] = torch.where(m_b > 0.5, blp_c.float(), 0.0).to(reg_gpu_dtype)
                all_base_lp = base_lp_buf
            else:
                all_base_lp = all_old_lp if cfg.imex_rnad else None
            mb = cfg.minibatch_size
            eff_mb = mb * ga
            compact_idx = compact_lm_indices(all_tgt[:, 5], eff_mb) if pfsp_envs_total > 0 else None
            train_n = int(compact_idx.numel()) if compact_idx is not None else batch_total
            # Pre-stage deferred exact-MC batch on GPU with 100% static minibatch shape `d_mb_static`
            # and fold its backward directly into each PPO step (convex gradient mix, zero extra
            # unanchored backbone AdamW steps, zero single-sample tail steps, zero scaler halving).
            d_obs_g = d_tok_g = d_eq_g = d_priv_g = d_z_g = d_md_g = d_oh_g = d_mask_g = d_mpb_g = d_opb_g = def_idx_table = None
            def_mb_cursor = 0
            if def_ready_batch is not None and def_mc_weight > 0.0 and def_val_bwd_step is not None:
                d_n = int(def_ready_batch["z_mc"].shape[0])
                max_total_mbs = max(1, cfg.ppo_epochs * math.ceil(train_n / mb))
                need_d = max_total_mbs * d_mb_static
                chunks_idx: list[torch.Tensor] = []
                have_d = 0
                while have_d < need_d:
                    p_d = torch.randperm(d_n, device=device)
                    chunks_idx.append(p_d)
                    have_d += d_n
                def_idx_table = torch.cat(chunks_idx, dim=0)[:need_d]
                d_obs_g = def_ready_batch["obs"].to(device, non_blocking=use_cuda)
                d_tok_g = def_ready_batch["tok"].to(device, non_blocking=use_cuda)
                d_eq_g = def_ready_batch["eq"].to(device, non_blocking=use_cuda)
                d_priv_g = def_ready_batch["priv"].to(device, non_blocking=use_cuda)
                d_z_g = def_ready_batch["z_mc"].to(device, non_blocking=use_cuda)
                if "my_deck" in def_ready_batch:
                    d_md_g = def_ready_batch["my_deck"].to(device, non_blocking=use_cuda)
                if "opp_hand" in def_ready_batch:
                    d_oh_g = def_ready_batch["opp_hand"].to(device, non_blocking=use_cuda)
                if "mask" in def_ready_batch:
                    d_mask_g = def_ready_batch["mask"].to(device, dtype=torch.bool, non_blocking=use_cuda)
                if "my_pile_bag" in def_ready_batch:
                    d_mpb_g = def_ready_batch["my_pile_bag"].to(device, non_blocking=use_cuda)
                if "opp_played_bag" in def_ready_batch:
                    d_opb_g = def_ready_batch["opp_played_bag"].to(device, non_blocking=use_cuda)
            zg_check_step = 1 if (cfg.use_critic_opp_hand and (train_n // eff_mb) >= 2) else 0
            if update == start_update + 1:
                probe_n = min(512, train_n)
                if compact_idx is not None:
                    probe_idx = compact_idx[:probe_n]
                    p_obs = all_obs.index_select(0, probe_idx)
                    p_tok = all_tok.index_select(0, probe_idx)
                    p_eq = all_eq.index_select(0, probe_idx)
                    p_mask = all_mask.index_select(0, probe_idx)
                    p_act = all_act.index_select(0, probe_idx)
                    p_md = all_md.index_select(0, probe_idx) if all_md is not None else None
                    p_mpb = all_mpb.index_select(0, probe_idx) if all_mpb is not None else None
                    p_opb = all_opb.index_select(0, probe_idx) if all_opb is not None else None
                else:
                    p_obs = all_obs[:probe_n]
                    p_tok = all_tok[:probe_n]
                    p_eq = all_eq[:probe_n]
                    p_mask = all_mask[:probe_n]
                    p_act = all_act[:probe_n]
                    p_md = all_md[:probe_n] if all_md is not None else None
                    p_mpb = all_mpb[:probe_n] if all_mpb is not None else None
                    p_opb = all_opb[:probe_n] if all_opb is not None else None
                probe = preflight_ratio_probe(
                    raw_model,
                    infer_net,
                    p_obs,
                    p_tok,
                    p_eq,
                    p_mask,
                    p_act,
                    amp_dtype=amp_dtype,
                    use_cuda=use_cuda,
                    my_deck_ids=p_md,
                    my_pile_bag_ids=p_mpb,
                    opp_played_bag_ids=p_opb,
                    use_live_encoder=isinstance(raw_model, RetaimNetV9),
                )
                if not all(math.isfinite(v) for v in probe.values()):
                    raise RuntimeError(f"[preflight] non-finite ratio probe at upd={update}: {probe}")
                print(
                    f"[preflight] ratio_probe (upd={update}, n={probe_n}): "
                    f"mean_abs_lr={probe['mean_abs_lr']:.6f} approx_kl={probe['approx_kl']:.6f} "
                    f"clip_frac={probe['clip_frac']:.4f} jensen_pg={probe['jensen_pg_loss']:.6f}"
                )
                effective_ppo_id_dropout = 0.0 if cfg.arch in ("v9", "v12") else cfg.id_dropout
                if effective_ppo_id_dropout == 0.0 and cfg.peg_beta == 0.0:
                    if probe["mean_abs_lr"] > 0.10 or probe["approx_kl"] > 0.02:
                        raise RuntimeError(
                            f"[preflight] catastrophic ratio divergence at upd={update}: {probe}"
                        )
                    warn_thresh = 0.025 if use_infer_amp else 0.002
                    if probe["mean_abs_lr"] > warn_thresh:
                        print(
                            f"[preflight] WARN (upd={update}): mean_abs_lr={probe['mean_abs_lr']:.6f} "
                            f"> {warn_thresh:.4f} (amp={use_infer_amp})"
                        )
            nan_count_gpu = torch.zeros((), device=device, dtype=torch.int32)
            bc_applied = False
            for epoch in range(cfg.ppo_epochs):
                epochs_run = epoch + 1
                perm = torch.randperm(train_n, device=device)
                if compact_idx is not None:
                    perm = compact_idx.index_select(0, perm)
                ep_akl = torch.zeros((), device=device, dtype=torch.float32)
                ep_mbs = 0
                micro_idx = 0
                ep_opt_steps = 0
                for start in range(0, train_n, mb):
                    idx = perm[start : start + mb]
                    is_first_micro = (micro_idx % ga) == 0
                    is_last_micro = ((micro_idx + 1) % ga == 0) or (start + mb >= train_n)
                    if is_first_micro:
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                    mark_step()
                    reg_slice = gpu_reg_lp.index_select(0, idx) if gpu_reg_lp is not None else None
                    base_slice = all_base_lp.index_select(0, idx) if all_base_lp is not None else None
                    ds_slice = all_downside.index_select(0, idx) if all_downside is not None else None
                    oh_slice = all_oh.index_select(0, idx) if all_oh is not None else None
                    mcg_slice = all_mc_grounded.index_select(0, idx) if all_mc_grounded is not None else None
                    md_slice = all_md.index_select(0, idx) if all_md is not None else None
                    mpb_slice = all_mpb.index_select(0, idx) if all_mpb is not None else None
                    opb_slice = all_opb.index_select(0, idx) if all_opb is not None else None
                    m_vec = fwd_bwd_step(
                        all_obs.index_select(0, idx),
                        all_tok.index_select(0, idx),
                        all_eq.index_select(0, idx),
                        all_priv.index_select(0, idx),
                        all_mask.index_select(0, idx),
                        all_act.index_select(0, idx),
                        all_tgt.index_select(0, idx),
                        all_hl.index_select(0, idx),
                        all_ko.index_select(0, idx),
                        all_surv.index_select(0, idx),
                        reg_slice,
                        base_slice,
                        ent_c_t,
                        lam_kl_t,
                        ds_slice,
                        oh_slice,
                        mcg_slice,
                        md_slice,
                        mpb_slice,
                        opb_slice,
                    )
                    if (
                        d_obs_g is not None
                        and def_idx_table is not None
                        and def_val_bwd_step is not None
                        and d_tok_g is not None
                        and d_eq_g is not None
                        and d_priv_g is not None
                        and d_z_g is not None
                    ):
                        d_idx = def_idx_table[def_mb_cursor : def_mb_cursor + d_mb_static]
                        def_mb_cursor += d_mb_static
                        mark_step()
                        def_val_bwd_step(
                            d_obs_g.index_select(0, d_idx),
                            d_tok_g.index_select(0, d_idx),
                            d_eq_g.index_select(0, d_idx),
                            d_priv_g.index_select(0, d_idx),
                            d_z_g.index_select(0, d_idx),
                            def_mc_weight_t,
                            d_md_g.index_select(0, d_idx) if d_md_g is not None else None,
                            d_oh_g.index_select(0, d_idx) if d_oh_g is not None else None,
                            d_mpb_g.index_select(0, d_idx) if d_mpb_g is not None else None,
                            d_opb_g.index_select(0, d_idx) if d_opb_g is not None else None,
                        )
                    if (
                        not health_gate.lp_consistency_checked
                        and update == start_update + 1
                        and epoch == 0
                        and mb_count == 0
                    ):
                        _malr = float(m_vec[13].item())
                        _akl0 = float(m_vec[7].item())
                        _ok_lp, _msg_lp = health_gate.check_lp_consistency(
                            _malr,
                            is_amp=use_infer_amp,
                            approx_kl=_akl0,
                            has_id_dropout=((0.0 if cfg.arch in ("v9", "v12") else cfg.id_dropout) > 0.0),
                        )
                        if not _ok_lp:
                            raise RuntimeError(f"[health_gate] {_msg_lp}")
                        print(
                            f"[health_gate] Gate 2 PASS (upd={update} mb=0): "
                            f"mean_abs_lr={_malr:.6f} akl={_akl0:.6f} (amp={use_infer_amp})"
                        )
                    if (
                        epoch == 0
                        and mb_count == 0
                        and cfg.peg_beta == 0.0
                        and update > start_update + 1
                        and health_gate.cfg.lp_periodic_every > 0
                        and (update % health_gate.cfg.lp_periodic_every == 0)
                    ):
                        _akl_p = float(m_vec[7].item())
                        _malr_p = float(m_vec[13].item())
                        _ok_p, _msg_p = health_gate.check_periodic_lp_consistency(
                            update, _akl_p, is_amp=use_infer_amp, mean_abs_lp_diff=_malr_p
                        )
                        if not _ok_p:
                            if (0.0 if cfg.arch in ("v9", "v12") else cfg.id_dropout) == 0.0:
                                if cfg.save_every > 0:
                                    save_p_obj = Path(save_stem)
                                    abort_stem = str(
                                        save_p_obj.parent / ".aborted" / f"{save_p_obj.name}_u{update}"
                                    )
                                    _save_full_checkpoint(
                                        model, ema_params, reg_net, reg_ema_params, optimizers, pfsp_pool, cfg, net_cfg,
                                        update - 1, global_steps, ema_adv_std,
                                        raw_decks_spec=raw_decks_spec, git_sha=git_sha,
                                        health_gate=health_gate, save_stem_override=abort_stem,
                                    )
                                    print(f"  [CKPT] Saved abort snapshot to {abort_stem}.*")
                                raise RuntimeError(f"[health_gate] {_msg_p}")
                            print(f"[health_gate] WARN (id_dropout={cfg.id_dropout}): {_msg_p}")
                    metrics_acc.add_(m_vec)
                    ep_akl.add_(m_vec[7])
                    mb_count += 1
                    ep_mbs += 1
                    micro_idx += 1
                    if is_last_micro:
                        # Evaluate KL early-stop trigger BEFORE BC so `preserve_bc_on_kl_stop`
                        # folds the 9-ply lethal-mine BC batch into the terminating PPO step
                        # (zero standalone opt.step, zero SlicedSOAP desync, zero extra syncs).
                        next_ep_opt_steps = ep_opt_steps + 1
                        kl_trip_intra = False
                        kl_trip_inter = False
                        if (next_ep_opt_steps % 4 == 0) and (ep_akl.item() / max(1, ep_mbs)) > PPO_TARGET_KL:
                            kl_trip_intra = True
                        elif (
                            start + mb >= train_n
                            and epoch + 1 < cfg.ppo_epochs
                            and (ep_akl.item() / max(1, ep_mbs)) > PPO_TARGET_KL
                        ):
                            kl_trip_inter = True
                        will_stop_after_step = kl_trip_intra or kl_trip_inter
                        is_final_ppo_step = (epoch == cfg.ppo_epochs - 1 and start + mb >= train_n) or (
                            cfg.preserve_bc_on_kl_stop and will_stop_after_step
                        )
                        ran_bc_this_step = False
                        if (
                            use_lethal_mine
                            and cfg.lethal_mine_coef > 0.0
                            and (not bc_applied)
                            and is_final_ppo_step
                        ):
                            if lethal_fut is not None:
                                lethal_stats = lethal_fut.result()
                                lethal_fut = None
                            if (
                                lethal_stats["written"] > 0
                                and lm_obs is not None
                                and lm_tok is not None
                                and lm_eq is not None
                                and lm_mask is not None
                                and lm_tgt is not None
                                and lm_md is not None
                            ):
                                k_bc = int(lethal_stats["written"])
                                bc_obs = lm_obs[:k_bc].to(device, dtype=obs_gpu_dtype, non_blocking=use_cuda)
                                bc_tok = lm_tok[:k_bc].to(device, non_blocking=use_cuda)
                                bc_eq = lm_eq[:k_bc].to(device, non_blocking=use_cuda)
                                bc_mask = lm_mask[:k_bc].to(device, non_blocking=use_cuda)
                                bc_tgt = lm_tgt[:k_bc].to(device, dtype=torch.long, non_blocking=use_cuda)
                                bc_md = lm_md[:k_bc].to(device, non_blocking=use_cuda)
                                with torch.amp.autocast(
                                    "cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None
                                ):
                                    bc_lp, _ = raw_model.forward_policy(
                                        bc_obs, bc_tok, bc_eq, bc_mask, my_deck_ids=bc_md, use_live_encoder=True
                                    )
                                bc_loss = F.nll_loss(bc_lp.float(), bc_tgt) * cfg.lethal_mine_coef
                                bc_loss.backward()
                                ran_bc_this_step = True
                        gn = _clip_grads_v9_or_default(model, raw_model, cfg)
                        if update == start_update + 1 and opt_step_count == 0:
                            g_val = float(gn.item())
                            g_clip = float(GLOBAL_GRAD_CLIP_NORM)
                            g_ratio = (g_val / g_clip) if g_clip > 0.0 else 0.0
                            warn_tag = " WARN (>10x clip)" if g_ratio > 10.0 else ""
                            print(
                                f"[preflight] u{update} step-0 grad_norm={g_val:.3f} "
                                f"clip={g_clip:.3f} ratio={g_ratio:.2f}x{warn_tag}"
                            )
                        if not health_gate.zero_grad_checked and update == start_update + 1 and opt_step_count == zg_check_step:
                            dead_params = health_gate.check_zero_grad(model.named_parameters())
                            if dead_params:
                                print(
                                    f"[health_gate] WARN: {len(dead_params)} active parameter(s) have zero grad on upd={update}: "
                                    f"{dead_params[:8]}"
                                )
                        if use_zero_sync_skip:
                            # Zero-sync device-side NaN skip (0 `.item()` stalls per minibatch)
                            # in lockstep across AdamW and SlicedSOAP.
                            is_fin = _record_nan_grad_skip(nan_count_gpu, gn)
                            found_inf_t = (~is_fin).to(torch.float32)
                            _zero_sync_step_optimizers(
                                optimizers, found_inf_t, grad_scale=zero_sync_scale_one
                            )
                            gnorm_acc.add_(torch.where(is_fin, gn.detach(), torch.zeros_like(gn)))
                            if ran_bc_this_step:
                                bc_applied = True
                            opt_step_count += 1
                            ep_opt_steps += 1
                        else:
                            if not bool(torch.isfinite(gn).item()):
                                upd_nan_skips += 1
                                for opt in optimizers:
                                    opt.zero_grad(set_to_none=True)
                                print(
                                    f"[warn] upd={update} epoch={epochs_run} non-finite grad_norm={gn.item()} "
                                    f"(skip {upd_nan_skips}/5 in this update)"
                                )
                                if upd_nan_skips >= 5:
                                    raise RuntimeError(
                                        f"Aborting at upd={update}: {upd_nan_skips} non-finite grad skips in one update"
                                    )
                                if kl_trip_inter:
                                    early_stopped = True
                                    break
                                continue
                            for opt in optimizers:
                                opt.step()
                            gnorm_acc.add_(gn.detach())
                            if ran_bc_this_step:
                                bc_applied = True
                            opt_step_count += 1
                            ep_opt_steps += 1
                        # Enforce intra-epoch PPO_TARGET_KL guard after opt.step() executes (H2).
                        if kl_trip_intra or kl_trip_inter:
                            early_stopped = True
                            break
                if early_stopped:
                    break
            if use_zero_sync_skip:
                upd_nan_skips = _check_nan_skips_abort(nan_count_gpu, update)
            # Mandatory thread-safety join if PPO early-stopped before the final minibatch.
            if lethal_fut is not None:
                lethal_stats = lethal_fut.result()
                lethal_fut = None
            # Optional Lean-PPG auxiliary distillation phase (Tier B1 Rescue #9)
            if cfg.ppg_every > 0 and (update % cfg.ppg_every == 0):
                ppg_perm = torch.randperm(train_n, device=device)
                if compact_idx is not None:
                    ppg_perm = compact_idx.index_select(0, ppg_perm)
                # Freeze post-PPO policy anchor log-probs in `.eval()` so `id_dropout` noise
                # never pollutes `bc_kl`. When `ppg_deferred_anchor` is enabled (B7), pre-draw
                # only the `n_ppg_mbs * d_mb_static` deferred indices needed by PPG to save 4-8x
                # anchor compute/VRAM with zero Dynamo recompiles.
                ppg_def_idx_table: torch.Tensor | None = None
                d_anchor_lp_g: torch.Tensor | None = None
                use_def_ppg_anc = (
                    def_ppg_bwd_step is not None
                    and d_obs_g is not None
                    and d_tok_g is not None
                    and d_eq_g is not None
                    and d_priv_g is not None
                    and d_z_g is not None
                    and d_mask_g is not None
                    and d_mb_static > 0
                    and d_obs_g.shape[0] > 0
                )
                if use_def_ppg_anc:
                    assert d_obs_g is not None
                    n_ppg_mbs = max(1, (train_n + mb - 1) // mb)
                    need_ppg_d = n_ppg_mbs * d_mb_static
                    ppg_def_idx_table = torch.randint(0, d_obs_g.shape[0], (need_ppg_d,), device=device)
                    d_anchor_lp_g = torch.empty(
                        (need_ppg_d, ACTION_SPACE_SIZE), device=device, dtype=reg_gpu_dtype
                    )
                anchor_lp_buf = torch.empty((train_n, ACTION_SPACE_SIZE), device=device, dtype=reg_gpu_dtype)
                prev_training = raw_model.training
                raw_model.eval()
                if isinstance(raw_model, RetaimNetV9):
                    raw_model.refresh_baked_gts_sem_()
                try:
                    with torch.no_grad():
                        for p0 in range(0, train_n, mb):
                            p_idx = ppg_perm[p0 : p0 + mb]
                            m_p = all_mask.index_select(0, p_idx)
                            o_p = all_obs.index_select(0, p_idx)
                            t_p = all_tok.index_select(0, p_idx)
                            e_p = all_eq.index_select(0, p_idx)
                            md_p = all_md.index_select(0, p_idx) if all_md is not None else None
                            mpb_p = all_mpb.index_select(0, p_idx) if all_mpb is not None else None
                            opb_p = all_opb.index_select(0, p_idx) if all_opb is not None else None
                            if ppg_anchor_step is not None and p_idx.shape[0] == mb:
                                mark_step()
                                anchor_lp_buf[p0 : p0 + mb] = ppg_anchor_step(o_p, t_p, e_p, m_p, md_p, mpb_p, opb_p)
                            else:
                                with torch.amp.autocast(
                                    "cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None
                                ):
                                    if is_v12:
                                        alp, _ = raw_model.forward_policy(
                                            o_p, t_p, e_p, m_p, my_pile_bag_ids=mpb_p, opp_played_bag_ids=opb_p
                                        )
                                    elif md_p is not None:
                                        alp, _ = raw_model.forward_policy(o_p, t_p, e_p, m_p, my_deck_ids=md_p)
                                    else:
                                        alp, _ = raw_model.forward_policy(o_p, t_p, e_p, m_p)
                                anchor_lp_buf[p0 : p0 + mb] = torch.where(m_p > 0.5, alp.float(), 0.0).to(
                                    reg_gpu_dtype
                                )
                        if (
                            ppg_def_idx_table is not None
                            and d_anchor_lp_g is not None
                            and d_obs_g is not None
                            and d_tok_g is not None
                            and d_eq_g is not None
                            and d_mask_g is not None
                        ):
                            n_def_anc = int(ppg_def_idx_table.shape[0])
                            for dp0 in range(0, n_def_anc, mb):
                                dp_idx = ppg_def_idx_table[dp0 : dp0 + mb]
                                dm_p = d_mask_g.index_select(0, dp_idx).float()
                                do_p = d_obs_g.index_select(0, dp_idx)
                                dt_p = d_tok_g.index_select(0, dp_idx)
                                de_p = d_eq_g.index_select(0, dp_idx)
                                dmd_p = d_md_g.index_select(0, dp_idx) if d_md_g is not None else None
                                dmpb_p = d_mpb_g.index_select(0, dp_idx) if d_mpb_g is not None else None
                                dopb_p = d_opb_g.index_select(0, dp_idx) if d_opb_g is not None else None
                                if ppg_anchor_step is not None and dp_idx.shape[0] == mb:
                                    mark_step()
                                    d_anchor_lp_g[dp0 : dp0 + mb] = ppg_anchor_step(do_p, dt_p, de_p, dm_p, dmd_p, dmpb_p, dopb_p)
                                else:
                                    with torch.amp.autocast(
                                        "cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None
                                    ):
                                        if is_v12:
                                            dalp, _ = raw_model.forward_policy(
                                                do_p, dt_p, de_p, dm_p, my_pile_bag_ids=dmpb_p, opp_played_bag_ids=dopb_p
                                            )
                                        elif dmd_p is not None:
                                            dalp, _ = raw_model.forward_policy(do_p, dt_p, de_p, dm_p, my_deck_ids=dmd_p)
                                        else:
                                            dalp, _ = raw_model.forward_policy(do_p, dt_p, de_p, dm_p)
                                    d_anchor_lp_g[dp0 : dp0 + dp_idx.shape[0]] = torch.where(
                                        dm_p > 0.5, dalp.float(), 0.0
                                    ).to(reg_gpu_dtype)
                finally:
                    raw_model.train(prev_training)
                assert ppg_aux_step is not None
                p_micro = 0
                for p0 in range(0, train_n, mb):
                    p_idx = ppg_perm[p0 : p0 + mb]
                    p_first = (p_micro % ga) == 0
                    p_last = ((p_micro + 1) % ga == 0) or (p0 + mb >= train_n)
                    if p_first:
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                    mark_step()
                    ds_p = all_downside.index_select(0, p_idx) if all_downside is not None else None
                    oh_p = all_oh.index_select(0, p_idx) if all_oh is not None else None
                    mcg_p = all_mc_grounded.index_select(0, p_idx) if all_mc_grounded is not None else None
                    md_p = all_md.index_select(0, p_idx) if all_md is not None else None
                    mpb_p = all_mpb.index_select(0, p_idx) if all_mpb is not None else None
                    opb_p = all_opb.index_select(0, p_idx) if all_opb is not None else None
                    nrs_p = all_nrs.index_select(0, p_idx) if all_nrs is not None else None
                    act_id_p = all_act_ids.index_select(0, p_idx) if all_act_ids is not None else None
                    ppg_aux_step(
                        all_obs.index_select(0, p_idx),
                        all_tok.index_select(0, p_idx),
                        all_eq.index_select(0, p_idx),
                        all_priv.index_select(0, p_idx),
                        all_mask.index_select(0, p_idx),
                        all_tgt.index_select(0, p_idx),
                        all_hl.index_select(0, p_idx),
                        all_ko.index_select(0, p_idx),
                        all_surv.index_select(0, p_idx),
                        anchor_lp_buf[p0 : p0 + mb],
                        ds_p,
                        oh_p,
                        mcg_p,
                        md_p,
                        nrs_p,
                        act_id_p,
                        mpb_p,
                        opb_p,
                    )
                    if (
                        def_ppg_bwd_step is not None
                        and ppg_def_idx_table is not None
                        and d_anchor_lp_g is not None
                        and d_obs_g is not None
                        and d_tok_g is not None
                        and d_eq_g is not None
                        and d_priv_g is not None
                        and d_z_g is not None
                        and d_mask_g is not None
                    ):
                        p_step = p0 // mb
                        d_s = p_step * d_mb_static
                        d_e = d_s + d_mb_static
                        d_idx_p = ppg_def_idx_table[d_s:d_e]
                        mark_step()
                        def_ppg_bwd_step(
                            d_obs_g.index_select(0, d_idx_p),
                            d_tok_g.index_select(0, d_idx_p),
                            d_eq_g.index_select(0, d_idx_p),
                            d_priv_g.index_select(0, d_idx_p),
                            d_z_g.index_select(0, d_idx_p),
                            d_mask_g.index_select(0, d_idx_p).float(),
                            d_anchor_lp_g[d_s:d_e],
                            def_mc_weight_t,
                            d_md_g.index_select(0, d_idx_p) if d_md_g is not None else None,
                            d_oh_g.index_select(0, d_idx_p) if d_oh_g is not None else None,
                            d_mpb_g.index_select(0, d_idx_p) if d_mpb_g is not None else None,
                            d_opb_g.index_select(0, d_idx_p) if d_opb_g is not None else None,
                        )
                    elif (
                        def_val_bwd_step is not None
                        and d_obs_g is not None
                        and d_tok_g is not None
                        and d_eq_g is not None
                        and d_priv_g is not None
                        and d_z_g is not None
                        and d_mb_static > 0
                        and d_obs_g.shape[0] > 0
                    ):
                        d_idx_p = torch.randint(0, d_obs_g.shape[0], (d_mb_static,), device=device)
                        mark_step()
                        def_val_bwd_step(
                            d_obs_g.index_select(0, d_idx_p),
                            d_tok_g.index_select(0, d_idx_p),
                            d_eq_g.index_select(0, d_idx_p),
                            d_priv_g.index_select(0, d_idx_p),
                            d_z_g.index_select(0, d_idx_p),
                            def_mc_weight_t,
                            d_md_g.index_select(0, d_idx_p) if d_md_g is not None else None,
                            d_oh_g.index_select(0, d_idx_p) if d_oh_g is not None else None,
                            d_mpb_g.index_select(0, d_idx_p) if d_mpb_g is not None else None,
                            d_opb_g.index_select(0, d_idx_p) if d_opb_g is not None else None,
                        )
                    p_micro += 1
                    if p_last:
                        # Fold R0EpisodeBuffer aux loss eagerly into the LAST PPG minibatch so
                        # it stays under PPG's `bc_kl` policy anchor & keeps SlicedSOAP step-locked.
                        if (
                            p0 + mb >= train_n
                            and r0_buf is not None
                            and len(r0_buf) > 0
                            and cfg.r0_aux_coef > 0.0
                        ):
                            r0_batch = r0_buf.sample_batch(256, device, py_rng)
                            if r0_batch is not None:
                                with torch.amp.autocast(
                                    "cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None
                                ):
                                    r0_spd_p, r0_ko_p, r0_duel_p = raw_model.forward_r0_aux(
                                        r0_batch["tok"],
                                        r0_batch["md"],
                                        use_live_encoder=True,
                                        ir_slot_dropout=cfg.ppg_ir_slot_dropout,
                                        ppg_id_dropout=cfg.ppg_id_dropout,
                                        ppg_char_id_dropout=cfg.ppg_char_id_dropout,
                                    )
                                r0_spd = F.smooth_l1_loss(r0_spd_p, r0_batch["speed"], beta=0.25)
                                r0_ko = F.cross_entropy(r0_ko_p, r0_batch["ko"])
                                r0_duel = F.binary_cross_entropy_with_logits(r0_duel_p, r0_batch["z"])
                                r0_loss = ((r0_spd + r0_ko + r0_duel) / 3.0) * cfg.r0_aux_coef
                                r0_loss.backward()
                        gn_p = _clip_grads_v9_or_default(model, raw_model, cfg)
                        if use_zero_sync_skip:
                            is_fin_p = _record_nan_grad_skip(nan_count_gpu, gn_p)
                            found_inf_p = (~is_fin_p).to(torch.float32)
                            _zero_sync_step_optimizers(
                                optimizers, found_inf_p, grad_scale=zero_sync_scale_one
                            )
                        elif bool(torch.isfinite(gn_p).item()):
                            for opt in optimizers:
                                opt.step()
                        else:
                            upd_nan_skips += 1
                            for opt in optimizers:
                                opt.zero_grad(set_to_none=True)
                            print(
                                f"[warn] upd={update} ppg non-finite grad_norm={gn_p.item()} "
                                f"(skip {upd_nan_skips}/5 in this update)"
                            )
                            if upd_nan_skips >= 5:
                                raise RuntimeError(
                                    f"Aborting at upd={update}: {upd_nan_skips} non-finite grad skips in one update"
                                )
                            continue
                if use_zero_sync_skip:
                    upd_nan_skips = _check_nan_skips_abort(nan_count_gpu, update)
            if use_cuda:
                torch.cuda.synchronize(device)
            prof_opt_ms = (time.perf_counter() - t_opt0) * 1000.0

            if isinstance(raw_model, RetaimNetV9):
                raw_model.refresh_baked_gts_sem_()
            # In-place sync shadow `infer_net` (with optional PEG lookahead), optional EMA `reg_net`, & update FP32 EMA / AA
            if peg_helper is not None:
                peg_helper.write_lookahead_into_(infer_net, raw_model)
            else:
                copy_state_into_net_(infer_net, {k: v.detach() for k, v in raw_model.named_parameters()})
            if aa_acc is not None:
                aa_acc.record(list(raw_model.named_parameters()))
            if use_rnad and cfg.reg_ema_tau > 0.0:
                with torch.no_grad():
                    if reg_ema_params is not None:
                        for p_m, p_reg, p_src in zip(
                            reg_ema_params, reg_net.parameters(), raw_model.parameters()
                        ):
                            p_m.lerp_(p_src.detach().float(), cfg.reg_ema_tau)
                            p_reg.copy_(p_m.to(dtype=p_reg.dtype), non_blocking=True)
                    else:
                        for p_reg, p_src in zip(reg_net.parameters(), raw_model.parameters()):
                            p_reg.lerp_(p_src.detach().to(dtype=p_reg.dtype), cfg.reg_ema_tau)
            reg_matches_infer = False
            if ema_params is not None:
                with torch.no_grad():
                    cur_params = [p.detach().float() for p in raw_model.parameters()]
                    eff_decay = _compute_effective_ema_decay(
                        cfg.ema_decay,
                        update,
                        upd,
                        total_target_updates,
                        cfg.lr_schedule,
                        warmup_updates=eff_warmup,
                    )
                    torch._foreach_lerp_(ema_params, cur_params, 1.0 - eff_decay)

            global_steps += batch_total
            done_upd = upd + 1
            last_done_upd = done_upd
            if (
                not frozen_opp_active
                and cfg.pfsp_pool_size > 0
                and cfg.pfsp_snapshot_every > 0
                and (done_upd % cfg.pfsp_snapshot_every == 0)
            ):
                pfsp_pool.push_snapshot(infer_net, global_steps, total_target_steps, py_rng)

            upd_ms = (time.perf_counter() - t_upd0) * 1000.0
            sps = batch_total / (upd_ms / 1000.0)

            should_log = (done_upd % max(1, cfg.log_every) == 0) or done_upd == start_update + 1 or done_upd == loop_end_upd
            trunk_rms: float | None = None
            redo_dead_ffn_pct: float | None = None
            if should_log:
                m = (metrics_acc / max(1, mb_count)).cpu().tolist()
                gn_val = (gnorm_acc / max(1, opt_step_count)).item()
                avg_r = (ep_rounds_sum / ep_done_cnt) if ep_done_cnt > 0 else 0.0
                focus_wr = (ep_focus_wins / ep_focus_cnt) if ep_focus_cnt > 0 else None
                sp_s0_wr = (ep_sp_s0_wins / ep_sp_s0_done) if ep_sp_s0_done > 0 else None
                r5p_frac = (
                    (ep_round_bins[2] + ep_round_bins[3]) / ep_done_cnt
                    if ep_done_cnt > 0
                    else 0.0
                )
                draw_frac = (ep_draws_cnt / ep_done_cnt) if ep_done_cnt > 0 else 0.0
                kl_flag = "!" if kl_to_ent_ratio > 10.0 else ""
                a_wr, r_wr, c_wr = pfsp_pool.tier_win_rates()
                pfsp_m = pfsp_pool.meta()
                vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if use_cuda else 0.0
                elapsed = time.perf_counter() - start_time
                mc_b = float(gae_sum["pwin_brier_mc"])
                mc_g = float(gae_sum["mc_grounded_frac"])
                adv_gap_s01 = float(gae_sum["adv_mean_s0"]) - float(gae_sum["adv_mean_s1"])
                print(
                    f"[upd={done_upd:4d}/{total_target_updates} steps={global_steps:9d}] "
                    f"{sps:7.0f} sps ({upd_ms:5.0f}ms: roll={prof_roll_ms:.0f} gae={prof_gae_ms:.0f} rnad={prof_rnad_ms:.0f} opt={prof_opt_ms:.0f}) "
                    f"vram={vram_mb:.0f}MB | loss={m[0]:.3f} pg={m[1]:.3f} vo={m[2]:.3f} vp={m[3]:.3f} bel={m[4]:.3f} aux={m[5]:.3f} "
                    f"ent={m[6]:.2f} ent_dec={m[12]:.2f} akl={m[7]:.4f} rkl={m[9]:.4f} gn={gn_val:.2f} | vo_ev={m[10]:.2f} vp_ev={m[11]:.2f} "
                    f"brier={pwin_brier:.3f} mc_b={mc_b:.3f} g={mc_g:.2f} kl/ent={kl_to_ent_ratio:.1f}{kl_flag} "
                    f"r={avg_r:.1f} r>=5={r5p_frac * 100:.1f}%"
                    + (f" s0={sp_s0_wr * 100:.1f}%" if sp_s0_wr is not None else "")
                    + f" pool={len(pfsp_pool)} t={elapsed:.0f}s"
                )
                with torch.no_grad():
                    all_p = [p.detach() for p in raw_model.parameters() if p.numel() > 0]
                    if all_p:
                        p_norms = torch._foreach_norm(all_p, 2.0)
                        p_norms_f = torch.stack([n.float() for n in p_norms])
                        param_l2_norm = float(torch.linalg.vector_norm(p_norms_f).item())
                        max_param_norm = float(p_norms_f.max().item())
                    else:
                        param_l2_norm = 0.0
                        max_param_norm = 0.0
                    trunk_p = [p.detach() for p in trunk_2d if p.numel() > 0]
                    if trunk_p:
                        t_norms = torch._foreach_norm(trunk_p, 2.0)
                        t_norms_f = torch.stack([n.float() for n in t_norms])
                        trunk_weight_norm = float(torch.linalg.vector_norm(t_norms_f).item())
                    else:
                        trunk_weight_norm = 0.0
                    if hasattr(raw_model, "measure_trunk_rms"):
                        was_tr = raw_model.training
                        raw_model.eval()
                        try:
                            s_n = min(256, int(all_obs.shape[0]))
                            s_md = all_md[:s_n] if all_md is not None else None
                            with (
                                RedoDeadFfnMonitor(raw_model) as redo_mon,
                                torch.amp.autocast(
                                    "cuda",
                                    dtype=amp_dtype,
                                    enabled=use_cuda and amp_dtype is not None,
                                ),
                            ):
                                trunk_rms = raw_model.measure_trunk_rms(
                                    all_obs[:s_n],
                                    all_tok[:s_n],
                                    all_eq[:s_n],
                                    my_deck_ids=s_md,
                                    allow_empty_deck=(s_md is None),
                                )
                            redo_dead_ffn_pct = redo_mon.dead_pct
                        finally:
                            raw_model.train(was_tr)
                row = {
                    "type": "train",
                    "update": done_upd,
                    "global_steps": global_steps,
                    "sps": round(sps, 1),
                    "upd_ms": round(upd_ms, 2),
                    "roll_ms": round(prof_roll_ms, 2),
                    "gae_ms": round(prof_gae_ms, 2),
                    "rnad_ms": round(prof_rnad_ms, 2),
                    "opt_ms": round(prof_opt_ms, 2),
                    "vram_mb": round(vram_mb, 1),
                    "loss": m[0],
                    "pg_loss": m[1],
                    "v_oracle_loss": m[2],
                    "v_pub_loss": m[3],
                    "belief_loss": m[4],
                    "aux_eor_loss": m[5],
                    "entropy": m[6],
                    "ent_dec": m[12],
                    "approx_kl": m[7],
                    "clip_frac": m[8],
                    "rnad_kl": m[9],
                    "grad_norm": gn_val,
                    "param_l2_norm": param_l2_norm,
                    "max_param_norm": max_param_norm,
                    "trunk_weight_norm": trunk_weight_norm,
                    "trunk_rms": trunk_rms,
                    "redo_dead_ffn_pct": redo_dead_ffn_pct,
                    "v_oracle_ev": m[10],
                    "v_pub_ev": m[11],
                    "pwin_brier": pwin_brier,
                    "pwin_brier_mc": mc_b,
                    "pwin_brier_boot": float(gae_sum["pwin_brier_boot"]),
                    "pwin_brier_mc_r0_2": float(gae_sum["pwin_brier_mc_r0_2"]),
                    "pwin_brier_mc_r3p": float(gae_sum["pwin_brier_mc_r3p"]),
                    "pwin_log_loss_mc": float(gae_sum["pwin_log_loss_mc"]),
                    "mc_grounded_frac": mc_g,
                    "adv_std_raw": adv_std_raw,
                    "adv_mean_s0": float(gae_sum["adv_mean_s0"]),
                    "adv_mean_s1": float(gae_sum["adv_mean_s1"]),
                    "adv_gap_s01": adv_gap_s01,
                    "pwin_bias_s0": float(gae_sum["pwin_bias_s0"]),
                    "pwin_bias_s1": float(gae_sum["pwin_bias_s1"]),
                    "mc_brier_s0": float(gae_sum["mc_brier_s0"]),
                    "mc_brier_s1": float(gae_sum["mc_brier_s1"]),
                    "adv_mean_sp": float(gae_sum["adv_mean_sp"]),
                    "adv_mean_pfsp": float(gae_sum["adv_mean_pfsp"]),
                    "pwin_brier_mc_sp": float(gae_sum["pwin_brier_mc_sp"]),
                    "pwin_bias_sp": float(gae_sum["pwin_bias_sp"]),
                    "ema_adv_std": ema_adv_std,
                    "lr": cur_lr,
                    "ent_coef": cur_ent_coef,
                    "hp_shaping_eff": hp_shaping_eff,
                    "rnad_eta_eff": cur_rnad_eta,
                    "lambda_kl": lambda_kl,
                    "kl_to_ent_ratio": kl_to_ent_ratio,
                    "epochs_run": epochs_run,
                    "early_stopped": early_stopped,
                    "avg_rounds": avg_r,
                    "round_bins": ep_round_bins,
                    "r5p_frac": r5p_frac,
                    "draw_frac": draw_frac,
                    "sp_s0_wr": sp_s0_wr,
                    "frozen_opp_wr": (ep_pfsp_wins / ep_pfsp_cnt) if (frozen_opp_active and ep_pfsp_cnt > 0) else None,
                    "frozen_opp_games": ep_pfsp_cnt if frozen_opp_active else 0,
                    "def_in_grounded": def_stats["in_grounded"],
                    "def_drained": def_stats["deferred_drained"],
                    "def_pending": def_stats["pending_steps"],
                    "def_dropped_pending": def_stats["dropped_pending_steps"],
                    "def_dropped_ready": def_stats["dropped_ready_steps"],
                    "focus_games": ep_focus_cnt,
                    "focus_wr": focus_wr,
                    "pfsp_anchors_wr": a_wr,
                    "pfsp_reservoir_wr": r_wr,
                    "pfsp_recent_wr": c_wr,
                    "pfsp_priority_entropy": pfsp_m["priority_entropy"],
                    "pfsp_picks_exploiter": pfsp_m["picks_exploiter"],
                    "pfsp_total_focus_games": pfsp_m["total_focus_games"],
                    "sp_frac": float(h_sp.mean().item()),
                    "val_mask_scope": "sp" if cfg.sp_only_value_loss else "lm",
                    "brier_scope": "lm",
                    "nan_grad_skips": upd_nan_skips,
                    "lethal_mined": lethal_stats["written"],
                    "r0_buf_len": len(r0_buf) if r0_buf is not None else 0,
                    "raw_decks_spec": raw_decks_spec,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")

            # Run Gate 4 (u50..100 pg_loss window) & Gate 5 (u20+ sp_s0_wr warn-only) on EVERY update,
            # independent of `--log-every`, so coarse logging can never skip or alias health gates.
            if should_log and trunk_rms is not None:
                _tr_warns, _tr_viols = health_gate.check_trunk_rms_explosion(done_upd, trunk_rms)
                for _tw in _tr_warns:
                    print(f"[health_gate] WARN at upd={done_upd}: {_tw}")
                if _tr_viols:
                    if cfg.save_every > 0:
                        save_p_obj = Path(save_stem)
                        abort_stem = str(
                            save_p_obj.parent / ".aborted" / f"{save_p_obj.name}_u{done_upd}"
                        )
                        _save_full_checkpoint(
                            model, ema_params, reg_net, reg_ema_params, optimizers, pfsp_pool,
                            cfg, net_cfg, done_upd, global_steps, ema_adv_std,
                            raw_decks_spec=raw_decks_spec, git_sha=git_sha,
                            health_gate=health_gate, save_stem_override=abort_stem,
                        )
                        print(f"  [CKPT] Saved abort snapshot to {abort_stem}.*")
                    raise RuntimeError(
                        f"[health_gate] FAIL at upd={done_upd}: " + " | ".join(_tr_viols)
                    )
            if done_upd >= 20:
                _hg_metrics: dict[str, float] = {"ep_sp_s0_done": float(ep_sp_s0_done)}
                if ep_sp_s0_done > 0:
                    _hg_metrics["sp_s0_wr"] = float(ep_sp_s0_wins / ep_sp_s0_done)
                if should_log:
                    _hg_metrics["pg_loss"] = float(m[1])
                elif health_gate.cfg.pg_loss_window_start <= done_upd <= health_gate.cfg.pg_loss_window_end:
                    _hg_metrics["pg_loss"] = float((metrics_acc[1] / max(1, mb_count)).item())
                _mc_g = float(gae_sum["mc_grounded_frac"])
                _b_r3p = float(gae_sum["pwin_brier_mc_r3p"])
                _b_r02 = float(gae_sum["pwin_brier_mc_r0_2"])
                if _mc_g > 0.0 and _b_r02 > 0.0 and _b_r3p > 0.0 and math.isfinite(_b_r3p) and math.isfinite(_b_r02):
                    _hg_metrics["pwin_brier_mc_r3p"] = _b_r3p
                    _hg_metrics["pwin_brier_mc_r0_2"] = _b_r02
                if should_log:
                    for _rms_warn in check_trunk_rms_ratio(raw_model):
                        print(f"[health_gate] WARN at upd={done_upd}: {_rms_warn}")
                for _hg_warn in health_gate.check_update_warnings(done_upd, _hg_metrics):
                    print(f"[health_gate] WARN at upd={done_upd}: {_hg_warn}")
                _hg_viols = health_gate.check_update_metrics(done_upd, _hg_metrics)
                if _hg_viols:
                    if cfg.save_every > 0:
                        save_p_obj = Path(save_stem)
                        abort_stem = str(save_p_obj.parent / ".aborted" / f"{save_p_obj.name}_u{done_upd}")
                        _save_full_checkpoint(
                            model, ema_params, reg_net, reg_ema_params, optimizers, pfsp_pool, cfg, net_cfg,
                            done_upd, global_steps, ema_adv_std,
                            raw_decks_spec=raw_decks_spec, git_sha=git_sha,
                            health_gate=health_gate, save_stem_override=abort_stem,
                        )
                        print(f"  [CKPT] Saved abort snapshot to {abort_stem}.*")
                    raise RuntimeError(
                        f"[health_gate] FAIL at upd={done_upd}: " + " | ".join(_hg_viols)
                    )

            pending_g6_viols: list[str] = []
            if cfg.eval_every > 0 and (done_upd % cfg.eval_every == 0) and not spot_watcher.should_stop():
                eval_net = _build_net(net_cfg).to(device).eval()
                if ema_params is not None:
                    sd_eval = {name: ep for (name, _), ep in zip(raw_model.named_parameters(), ema_params)}
                else:
                    sd_eval = {name: p.detach() for name, p in raw_model.named_parameters()}
                eval_net.load_state_dict(sd_eval, strict=True)
                if isinstance(eval_net, RetaimNetV9):
                    eval_net.refresh_baked_gts_sem_()
                meta_cand = _resolve_deck_spec("decks/meta.toml")
                meta_eval_path = meta_cand if (meta_cand is not None and Path(meta_cand).exists()) else "v7.3"
                rep = evaluate_generalization_suite(eval_net, device, meta_eval_path, 16, amp_dtype)
                meta_d2 = evaluate_pool_detailed(eval_net, device, meta_eval_path, "meta", cfg.eval_games, True, 2, amp_dtype)
                wr_d2 = meta_d2.wr
                unseen_d2 = evaluate_pool(eval_net, device, None, "unseen", cfg.eval_games, True, 2, amp_dtype)
                pool_d2_m = (
                    evaluate_pool_detailed(eval_net, device, cfg.decks_path, "meta", cfg.eval_games, True, 2, amp_dtype)
                    if (cfg.decks_path is not None and not _same_deck_pool(cfg.decks_path, meta_eval_path))
                    else meta_d2
                )
                pool_d2 = pool_d2_m.wr
                extra = ""
                f_wr_d2 = None
                if cfg.focus_decks_path is not None:
                    f_wr_d2 = evaluate_focus_vs_pool(
                        eval_net, device, cfg.focus_decks_path, meta_eval_path, cfg.eval_games, True, 2, amp_dtype
                    )
                    extra = f" | focus_vs_d2={f_wr_d2 * 100:.1f}%"
                markout_qv: float | None = None
                markout_qv_meta: float | None = None
                in_dist_decks = (
                    str(_resolve_deck_toml_path(cfg.decks_path))
                    if cfg.decks_path is not None
                    else (meta_eval_path if Path(meta_eval_path).exists() else None)
                )
                sharp_eval_spec = (
                    str(_resolve_deck_toml_path(cfg.sharp_decks_path))
                    if cfg.sharp_decks_path is not None
                    else None
                )
                markout_kwargs: dict[str, Any] = {
                    "num_roots": 512,
                    "seed": cfg.seed + done_upd,
                    "amp_dtype": amp_dtype,
                    "warmup_steps": (8, 20, 36),
                    "top_k": 8,
                    "unbiased_tail": True,
                    "tail_seed": cfg.seed + done_upd * 17,
                    "stochastic_warmup": True,
                    "independent_envs": True,
                    "v9_curriculum": cfg.v9_curriculum,
                    "sharp_decks_path": sharp_eval_spec,
                    "v9_slice_probs": cfg.v9_slice_probs,
                    "v9_sharp_mirror_prob": cfg.v9_sharp_mirror_prob,
                }
                if done_upd >= health_gate.cfg.markout_min_update:
                    markout_qv = measure_on_policy_1ply_markout(
                        eval_net,
                        device,
                        in_dist_decks,
                        **markout_kwargs,
                    )
                    if markout_qv is not None:
                        extra += f" | q-v={markout_qv:+.4f}"
                    if cfg.v9_curriculum:
                        markout_qv_meta = measure_on_policy_1ply_markout(
                            eval_net,
                            device,
                            meta_eval_path if Path(meta_eval_path).exists() else None,
                            num_roots=256,
                            seed=cfg.seed + done_upd + 7919,
                            amp_dtype=amp_dtype,
                            warmup_steps=(8, 20, 36),
                            top_k=8,
                            unbiased_tail=True,
                            tail_seed=cfg.seed + done_upd * 17 + 7919,
                            stochastic_warmup=True,
                            independent_envs=True,
                        )
                        if markout_qv_meta is not None:
                            extra += f" | q-v_meta={markout_qv_meta:+.4f}"
                print(
                    f"  [EVAL upd={done_upd}] rnd(meta={rep.meta_wr * 100:.1f}% mut={rep.mutated_meta_wr * 100:.1f}% "
                    f"unseen={rep.unseen_synergy_wr * 100:.1f}%) | vsSearch(d=2, n={cfg.eval_games}): "
                    f"meta={wr_d2 * 100:.1f}% (S0={meta_d2.s0_wr * 100:.0f}%/S1={meta_d2.s1_wr * 100:.0f}% mc_b={meta_d2.pwin_mc_brier:.3f} ece={meta_d2.pwin_ece:.3f}) "
                    f"pool={pool_d2 * 100:.1f}% unseen={unseen_d2 * 100:.1f}%{extra}"
                )
                raw_qv: float | None = None
                ema_qv: float | None = markout_qv if ema_params is not None else None
                if (
                    markout_qv is not None
                    and ema_params is not None
                    and abs(markout_qv) > health_gate.cfg.markout_max_abs_gap
                ):
                    raw_sd = {name: p.detach() for name, p in raw_model.named_parameters()}
                    eval_net.load_state_dict(raw_sd, strict=True)
                    if isinstance(eval_net, RetaimNetV9):
                        eval_net.refresh_baked_gts_sem_()
                    raw_qv = measure_on_policy_1ply_markout(
                        eval_net,
                        device,
                        in_dist_decks,
                        **markout_kwargs,
                    )
                    if (
                        raw_qv is not None
                        and abs(raw_qv) <= health_gate.cfg.markout_max_abs_gap
                        and (abs(markout_qv) - abs(raw_qv)) > 0.015
                    ):
                        print(
                            f"[health_gate] WARN at upd={done_upd}: "
                            f"EMA weight-lag markout (ema={markout_qv:+.4f}, raw={raw_qv:+.4f}); "
                            "resyncing ema_params <- raw_model"
                        )
                        with torch.no_grad():
                            for dst, src in zip(ema_params, raw_model.parameters()):
                                dst.copy_(src.detach().float())
                        markout_qv = raw_qv
                    else:
                        raw_str = "None" if raw_qv is None else f"{raw_qv:+.4f}"
                        print(
                            f"[health_gate] WARN at upd={done_upd}: "
                            f"EMA & raw markout check (ema={markout_qv:+.4f}, raw={raw_str})"
                        )
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "type": "eval",
                                "update": done_upd,
                                "global_steps": global_steps,
                                "meta_wr": rep.meta_wr,
                                "mutated_meta_wr": rep.mutated_meta_wr,
                                "unseen_synergy_wr": rep.unseen_synergy_wr,
                                "vs_search_d2_wr": wr_d2,
                                "vs_search_d2_s0_wr": meta_d2.s0_wr,
                                "vs_search_d2_s1_wr": meta_d2.s1_wr,
                                "vs_search_d2_avg_rounds": meta_d2.avg_rounds,
                                "vs_search_d2_r5p_frac": meta_d2.r5p_frac,
                                "vs_search_d2_r5p_wr": meta_d2.r5p_wr,
                                "vs_search_d2_draw_frac": meta_d2.draw_frac,
                                "vs_search_d2_pwin_mc_brier": meta_d2.pwin_mc_brier,
                                "vs_search_d2_pwin_ece": meta_d2.pwin_ece,
                                "vs_search_d2_paired": [meta_d2.both_win, meta_d2.split, meta_d2.both_loss],
                                "pool_vs_search_d2_wr": pool_d2,
                                "pool_vs_search_d2_s0_wr": pool_d2_m.s0_wr,
                                "pool_vs_search_d2_s1_wr": pool_d2_m.s1_wr,
                                "unseen_vs_search_d2_wr": unseen_d2,
                                "focus_vs_search_d2_wr": f_wr_d2,
                                "on_policy_q_minus_v": markout_qv,
                                "on_policy_q_minus_v_meta": markout_qv_meta,
                                "on_policy_q_minus_v_ema": ema_qv,
                                "on_policy_q_minus_v_raw": raw_qv,
                            }
                        )
                        + "\n"
                    )
                if markout_qv is not None:
                    pending_g6_viols = health_gate.check_update_metrics(
                        done_upd, {"on_policy_q_minus_v": markout_qv}
                    )
                    if not pending_g6_viols and abs(markout_qv) > 0.030:
                        strike = health_gate.markout_consec_fails
                        streak_tag = (
                            f" (strike {strike}/{health_gate.cfg.markout_consec_required})"
                            if strike > 0
                            else ""
                        )
                        print(
                            f"[health_gate] WARN at upd={done_upd}: "
                            f"on-policy E_pi[Q_1ply - V_pub]={markout_qv:+.4f} exceeds +/-0.030{streak_tag}"
                        )
                del eval_net

            if (
                cfg.save_every > 0
                and (done_upd % cfg.save_every == 0 or done_upd == loop_end_upd)
                and not spot_watcher.should_stop()
            ):
                _save_full_checkpoint(
                    model, ema_params, reg_net, reg_ema_params, optimizers, pfsp_pool, cfg, net_cfg,
                    done_upd, global_steps, ema_adv_std,
                    raw_decks_spec=raw_decks_spec, git_sha=git_sha,
                    health_gate=health_gate,
                )
                last_saved_upd = done_upd
                if aa_acc is not None:
                    aa_sd = aa_acc.extrapolate_state_dict()
                    if aa_sd is not None:
                        _export_ckpt(aa_sd, f"{save_stem}.aa.safetensors", net_cfg, dtype=torch.float32)
                print(f"  [CKPT] Saved {save_stem}.{{safetensors,ema.safetensors,opt.safetensors,state.json,meta.json}}")

            if (
                cfg.champ_ckpt_path is not None
                and cfg.champ_eval_every > 0
                and (done_upd % cfg.champ_eval_every == 0 or done_upd == loop_end_upd)
                and not spot_watcher.should_stop()
            ):
                from .cuda_arena import run_cuda_arena_pool

                cand_pools: list[tuple[str, str]] = []
                for plabel, pspec in (
                    ("meta", "decks/meta.toml"),
                    ("live_meta_overlay", "runs/live_meta_overlay.toml"),
                ):
                    resolved = _resolve_deck_spec(pspec)
                    if resolved is not None and Path(resolved).exists():
                        cand_pools.append((plabel, resolved))
                if cand_pools:
                    champ_net, champ_arch = load_eval_net(
                        cfg.champ_ckpt_path, device, attn_backend=cfg.attn_backend
                    )
                    eval_variants: list[tuple[str, dict[str, torch.Tensor]]] = [
                        ("raw", {name: p.detach() for name, p in raw_model.named_parameters()})
                    ]
                    if ema_params is not None:
                        eval_variants.append(
                            ("ema", {name: ep for (name, _), ep in zip(raw_model.named_parameters(), ema_params)})
                        )
                    cand_net = _build_net(net_cfg).to(device).eval()
                    champ_rows: list[dict[str, Any]] = []
                    for vname, sd_v in eval_variants:
                        cand_net.load_state_dict(sd_v, strict=True)
                        if isinstance(cand_net, RetaimNetV9):
                            cand_net.refresh_baked_gts_sem_()
                        for plabel, ppath in cand_pools:
                            ares = run_cuda_arena_pool(
                                cand_net,
                                champ_net,
                                device,
                                ppath,
                                plabel,
                                num_games=cfg.champ_eval_games,
                                seed=cfg.seed,
                                amp_dtype=amp_dtype,
                            )
                            champ_rows.append(
                                {
                                    "variant": vname,
                                    "pool": plabel,
                                    "elo": ares.elo_delta,
                                    "ci_lo": ares.paired_elo_ci_95[0],
                                    "ci_hi": ares.paired_elo_ci_95[1],
                                    "score": ares.a_score,
                                    "brier": ares.brier_a,
                                    "ece": ares.ece_a,
                                }
                            )
                            print(
                                f"  [CHAMP upd={done_upd} {vname} {plabel} vs {champ_arch}] "
                                f"elo={ares.elo_delta:+.1f} [{ares.paired_elo_ci_95[0]:+.1f}, {ares.paired_elo_ci_95[1]:+.1f}] "
                                f"score={ares.a_score * 100:.1f}% brier={ares.brier_a} ece={ares.ece_a}"
                            )
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(
                            json.dumps(
                                {
                                    "type": "champ_arena",
                                    "update": done_upd,
                                    "global_steps": global_steps,
                                    "champ_ckpt": cfg.champ_ckpt_path,
                                    "results": champ_rows,
                                }
                            )
                            + "\n"
                        )
                    del cand_net, champ_net
                    if use_cuda:
                        torch.cuda.empty_cache()
            if pending_g6_viols:
                raise RuntimeError(
                    f"[health_gate] FAIL at upd={done_upd}: " + " | ".join(pending_g6_viols)
                )
    finally:
        preempted = spot_watcher.should_stop()
        spot_watcher.close()
        if executor is not None:
            executor.shutdown(wait=True)
        if lethal_executor is not None:
            lethal_executor.shutdown(wait=True)
        if preempted and cfg.save_every > 0 and last_done_upd > last_saved_upd:
            _save_full_checkpoint(
                model, ema_params, reg_net, reg_ema_params, optimizers, pfsp_pool, cfg, net_cfg,
                last_done_upd, global_steps, ema_adv_std,
                raw_decks_spec=raw_decks_spec, git_sha=git_sha,
                health_gate=health_gate,
            )


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Retaim Invokation SOTA Blackwell PyTorch RL Trainer")
    parser.add_argument(
        "--preset",
        default="blackwell",
        choices=list(PRESETS),
    )
    parser.add_argument("--arch", choices=["v6", "v7", "v9", "v12"])
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument(
        "--target-updates",
        type=int,
        help="Absolute target update index (overrides relative --updates on --resume to prevent schedule drift)",
    )
    parser.add_argument(
        "--stop-at-update",
        type=int,
        help="Stop loop early at this absolute update index while keeping --target-updates schedule bounds intact",
    )
    parser.add_argument("--champ-ckpt", type=str, help="Frozen champion .safetensors for inline cuda_arena checks")
    parser.add_argument("--champ-eval-every", type=int, help="Interval (updates) for inline --champ-ckpt cuda_arena")
    parser.add_argument("--champ-eval-games", type=int, help="Games per pool for inline --champ-ckpt cuda_arena (default 512)")
    parser.add_argument("--minibatch", type=int)
    parser.add_argument("--grad-accum", type=int, help="Accumulate N microbatches per optimizer step (eff_mb = minibatch * grad_accum)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--ppg-every", type=int)
    parser.add_argument("--ppg-beta-kl", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-schedule", choices=["cosine", "wsd"])
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--warmup-updates", type=int)
    parser.add_argument("--ent-coef", type=float)
    parser.add_argument("--ent-coef-end", type=float)
    parser.add_argument(
        "--sp-only-value-loss",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Restrict value losses and EV metrics to self-play transitions (pass --no-sp-only-value-loss to disable)",
    )
    parser.add_argument("--pwin-z-weight", type=float)
    parser.add_argument(
        "--critic-opp-hand",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Enable training-only IAAC opp_hand_ids[10] residual feeding critic_hl ONLY (stripped on export)",
    )
    parser.add_argument(
        "--deferred-mc-value",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Enable cross-rollout deferred exact-MC value supervision (0%% self-bootstrap & 0%% T=128 bias)",
    )
    parser.add_argument(
        "--gpu-deferred-mc",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Use GPU-resident GpuDeferredMcBuffer (default ON on CUDA when num_envs <= 2048)",
    )
    parser.add_argument(
        "--def-mc-max-pending",
        type=int,
        help="Max pending steps per env for GpuDeferredMcBuffer (default 256)",
    )
    parser.add_argument("--iaac-pwin-teacher", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--r0-balance-seats", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--ppg-deferred-anchor", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--preserve-bc-on-kl-stop", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--stratify-adv-by-sp", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--resume-continuous-hp-shaping", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--mask-adt-entropy", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--pfsp-fp32-snapshots", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--schema-version", type=int, choices=[9, 10, 12])
    parser.add_argument("--v10-bus-tables", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--factored-mulligan",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Toggle #14 fixed-shape [B,10] factored Bernoulli mulligan in model_v12 (default False for Probe 12.3)",
    )
    parser.add_argument("--static-sem-v12", type=str, help="Optional sidecar path to static_sem_v12.bin")
    parser.add_argument("--gts-bus-v12", type=str, help="Optional sidecar path to gts_bus_v12.bin")
    parser.add_argument("--active-pfsp-opps", type=int, help="Concurrent PFSP shadow-net opponent slots (1..=4, default 1)")
    parser.add_argument("--select-ent-floor", type=float, help="Extra SelectCard entropy floor coefficient (default 0.0)")
    parser.add_argument("--select-ent-target-ratio", type=float, help="Target entropy ratio * log(k) for SelectCard hinge floor (default 0.0)")
    parser.add_argument("--deck-temp-alpha", type=float, help="Deck sampling weight tempering exponent (default 1.0)")
    parser.add_argument("--min-char-card-floor", default=None, action=argparse.BooleanOptionalAction, help="Enforce minimum char/card representation floor during deck sampling")
    parser.add_argument("--cross-slice-sharp-prob", type=float, help="Probability of sharp deck cross-slice pairing (default 0.0)")
    parser.add_argument("--frozen-opp", type=str, help="Frozen v6/v7/v9 .safetensors opponent for BR exploiter probes")
    parser.add_argument("--frozen-opp-ratio", type=float, help="Fraction of envs playing --frozen-opp (default 1.0)")
    parser.add_argument("--hp-shaping", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--mg-gae", action="store_true")
    parser.add_argument("--mg-lambda-coarse", type=float)
    parser.add_argument("--mg-lambda-fine", type=float)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--swiglu", action="store_true")
    parser.add_argument("--relu-sq", action="store_true")
    parser.add_argument("--ffn-mult", type=int, choices=[2, 3])
    parser.add_argument("--actor-h3-blocks", type=int, choices=[0, 1, 2, 3])
    parser.add_argument("--critic-h3-blocks", type=int, choices=[0, 1, 2, 3])
    parser.add_argument("--id-dropout", type=float)
    parser.add_argument("--attn", choices=["hybrid", "efficient", "sdpa", "flex", "math"])
    parser.add_argument("--compile", "--compile-mode", dest="compile_mode", choices=["none", "default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    parser.add_argument("--precision", choices=["bf16", "f16", "f32"])
    parser.add_argument("--optimizer", choices=["adamw", "muon", "sliced-muon", "sliced-soap"])
    parser.add_argument("--soap-freq", type=int)
    parser.add_argument("--max-precond-dim", type=int, help="Max SlicedSOAP precondition dim (0 = d_model)")
    parser.add_argument("--muon-momentum", type=float)
    parser.add_argument("--muon-include-qkv", action="store_true")
    parser.add_argument("--simba-proj", action="store_true")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--fp8-recipe", choices=["rowwise", "tensorwise"])
    parser.add_argument("--ema-decay", type=float)
    parser.add_argument("--exploiter-ratio", type=float)
    parser.add_argument("--pfsp-pool-size", type=int)
    parser.add_argument("--pfsp-snapshot-every", type=int)
    parser.add_argument("--pfsp-switch-every", type=int)
    parser.add_argument("--rnad-eta", type=float)
    parser.add_argument("--rnad-eta-end", type=float)
    parser.add_argument("--rnad-sync", type=int)
    parser.add_argument("--reg-ema-tau", type=float)
    parser.add_argument("--imex-rnad", action="store_true")
    parser.add_argument("--imex-h-eff", type=float)
    parser.add_argument("--peg-beta", type=float)
    parser.add_argument("--aa-window", type=int)
    parser.add_argument("--decks", type=str)
    parser.add_argument("--blend-decks", type=str)
    parser.add_argument("--blend-ratio", type=float)
    parser.add_argument("--focus-decks", type=str)
    parser.add_argument("--focus-ratio", type=float)
    parser.add_argument("--mix-random", type=float)
    parser.add_argument("--mutate-ratio", type=float)
    parser.add_argument("--log-every", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-games", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--save", type=str)
    parser.add_argument("--resume", type=str)
    parser.add_argument("--init-from", type=str, help="Initialize weights from a .safetensors checkpoint and start fresh at upd=0")
    parser.add_argument("--keep-pfsp-from", type=str, help="When used with --init-from, load PFSP snapshots from this checkpoint stem")
    parser.add_argument("--allow-resume-override", action="store_true", help="Allow --weight-decay / --muon-momentum CLI flags to override resumed optimizer state")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-gts-ir-net", action="store_true")
    parser.add_argument("--use-gts-ir-net", action="store_true")
    parser.add_argument("--block-attnres", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--sheaf-equip", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--full-bus96", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--r0-deck-compiler", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--simple-deck-pool", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--adt-modes", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--isotropic-96", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--peri-ln", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--attnres-groups", type=int)
    parser.add_argument("--v9-curriculum", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument("--v9-slice-probs", type=str)
    parser.add_argument("--v9-sharp-mirror-prob", type=float)
    parser.add_argument("--sharp-decks", type=str)
    parser.add_argument("--lethal-mine-cap", type=int)
    parser.add_argument("--lethal-mine-coef", type=float)
    parser.add_argument("--nrs-aux-coef", type=float)
    parser.add_argument("--r0-aux-coef", type=float)
    parser.add_argument("--gts-ir-aux-coef", type=float)
    parser.add_argument("--deck-dropout", type=float)
    parser.add_argument("--id-soft-cap-radius", type=float)
    parser.add_argument("--id-emb-wd", type=float)
    parser.add_argument("--gts-encoder-lr-scale", type=float)
    parser.add_argument("--gts-encoder-grad-clip", type=float)
    parser.add_argument("--ppg-id-dropout", type=float)
    parser.add_argument("--ppg-char-id-dropout", type=float)
    parser.add_argument("--ppg-ir-slot-dropout", type=float)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    cfg = preset_config(args.preset)
    for attr, cli in (
        ("arch", "arch"),
        ("num_envs", "num_envs"),
        ("rollout_steps", "rollout_steps"),
        ("total_updates", "updates"),
        ("target_updates", "target_updates"),
        ("stop_at_update", "stop_at_update"),
        ("champ_ckpt_path", "champ_ckpt"),
        ("champ_eval_every", "champ_eval_every"),
        ("champ_eval_games", "champ_eval_games"),
        ("minibatch_size", "minibatch"),
        ("grad_accum", "grad_accum"),
        ("ppo_epochs", "epochs"),
        ("ppg_every", "ppg_every"),
        ("ppg_beta_kl", "ppg_beta_kl"),
        ("lr", "lr"),
        ("lr_schedule", "lr_schedule"),
        ("weight_decay", "weight_decay"),
        ("warmup_updates", "warmup_updates"),
        ("ent_coef", "ent_coef"),
        ("ent_coef_end", "ent_coef_end"),
        ("pwin_z_weight", "pwin_z_weight"),
        ("frozen_opp_path", "frozen_opp"),
        ("frozen_opp_ratio", "frozen_opp_ratio"),
        ("hp_shaping", "hp_shaping"),
        ("gamma", "gamma"),
        ("mg_lambda_coarse", "mg_lambda_coarse"),
        ("mg_lambda_fine", "mg_lambda_fine"),
        ("d_model", "d_model"),
        ("n_heads", "heads"),
        ("n_layers", "layers"),
        ("ffn_mult", "ffn_mult"),
        ("actor_h3_blocks", "actor_h3_blocks"),
        ("critic_h3_blocks", "critic_h3_blocks"),
        ("id_dropout", "id_dropout"),
        ("attn_backend", "attn"),
        ("compile_mode", "compile_mode"),
        ("precision", "precision"),
        ("optimizer", "optimizer"),
        ("soap_freq", "soap_freq"),
        ("max_precond_dim", "max_precond_dim"),
        ("def_mc_max_pending", "def_mc_max_pending"),
        ("muon_momentum", "muon_momentum"),
        ("ema_decay", "ema_decay"),
        ("exploiter_ratio", "exploiter_ratio"),
        ("pfsp_pool_size", "pfsp_pool_size"),
        ("pfsp_snapshot_every", "pfsp_snapshot_every"),
        ("pfsp_switch_every", "pfsp_switch_every"),
        ("rnad_eta", "rnad_eta"),
        ("rnad_eta_end", "rnad_eta_end"),
        ("rnad_sync_every", "rnad_sync"),
        ("reg_ema_tau", "reg_ema_tau"),
        ("imex_h_eff", "imex_h_eff"),
        ("peg_beta", "peg_beta"),
        ("aa_window", "aa_window"),
        ("decks_path", "decks"),
        ("blend_decks_path", "blend_decks"),
        ("blend_ratio", "blend_ratio"),
        ("focus_decks_path", "focus_decks"),
        ("focus_ratio", "focus_ratio"),
        ("mix_random", "mix_random"),
        ("mutate_ratio", "mutate_ratio"),
        ("log_every", "log_every"),
        ("eval_every", "eval_every"),
        ("eval_games", "eval_games"),
        ("save_every", "save_every"),
        ("save_path", "save"),
        ("resume_path", "resume"),
        ("init_from_path", "init_from"),
        ("keep_pfsp_from", "keep_pfsp_from"),
        ("attnres_groups", "attnres_groups"),
        ("sharp_decks_path", "sharp_decks"),
        ("v9_sharp_mirror_prob", "v9_sharp_mirror_prob"),
        ("lethal_mine_cap", "lethal_mine_cap"),
        ("lethal_mine_coef", "lethal_mine_coef"),
        ("nrs_aux_coef", "nrs_aux_coef"),
        ("r0_aux_coef", "r0_aux_coef"),
        ("gts_ir_aux_coef", "gts_ir_aux_coef"),
        ("deck_dropout", "deck_dropout"),
        ("id_soft_cap_radius", "id_soft_cap_radius"),
        ("id_emb_wd", "id_emb_wd"),
        ("gts_encoder_lr_scale", "gts_encoder_lr_scale"),
        ("gts_encoder_grad_clip", "gts_encoder_grad_clip"),
        ("ppg_id_dropout", "ppg_id_dropout"),
        ("ppg_char_id_dropout", "ppg_char_id_dropout"),
        ("ppg_ir_slot_dropout", "ppg_ir_slot_dropout"),
        ("active_pfsp_opps", "active_pfsp_opps"),
        ("select_ent_floor", "select_ent_floor"),
        ("select_ent_target_ratio", "select_ent_target_ratio"),
        ("deck_temp_alpha", "deck_temp_alpha"),
        ("cross_slice_sharp_prob", "cross_slice_sharp_prob"),
        ("seed", "seed"),
    ):
        val = getattr(args, cli)
        if val is not None:
            setattr(cfg, attr, val)
    if args.weight_decay is not None:
        cfg.explicit_weight_decay = True
    if args.id_emb_wd is not None:
        cfg.explicit_id_emb_wd = True
    if args.muon_momentum is not None:
        cfg.explicit_muon_momentum = True
    if args.hp_shaping is not None:
        cfg.explicit_hp_shaping = True
    if args.allow_resume_override:
        cfg.allow_resume_override = True
    if args.muon_include_qkv:
        cfg.muon_include_qkv = True
    if args.sp_only_value_loss is not None:
        cfg.sp_only_value_loss = bool(args.sp_only_value_loss)
    if args.critic_opp_hand is not None:
        cfg.use_critic_opp_hand = bool(args.critic_opp_hand)
    if args.deferred_mc_value is not None:
        cfg.deferred_mc_value = bool(args.deferred_mc_value)
    if args.gpu_deferred_mc is not None:
        cfg.gpu_deferred_mc = bool(args.gpu_deferred_mc)
    for field_name, arg_name in (
        ("use_iaac_pwin_teacher", "iaac_pwin_teacher"),
        ("r0_balance_seats", "r0_balance_seats"),
        ("ppg_deferred_anchor", "ppg_deferred_anchor"),
        ("preserve_bc_on_kl_stop", "preserve_bc_on_kl_stop"),
        ("stratify_adv_by_sp", "stratify_adv_by_sp"),
        ("resume_continuous_hp_shaping", "resume_continuous_hp_shaping"),
        ("mask_adt_entropy", "mask_adt_entropy"),
        ("pfsp_fp32_snapshots", "pfsp_fp32_snapshots"),
    ):
        val = getattr(args, arg_name)
        if val is not None:
            setattr(cfg, field_name, bool(val))
    if args.no_gts_ir_net and args.use_gts_ir_net:
        raise ValueError("--no-gts-ir-net and --use-gts-ir-net are mutually exclusive")
    if args.no_gts_ir_net:
        cfg.use_gts_ir_net = False
    elif args.use_gts_ir_net:
        cfg.use_gts_ir_net = True
    if args.block_attnres is not None:
        cfg.use_block_attnres = bool(args.block_attnres)
    for field_name, arg_name in (
        ("use_sheaf_equip", "sheaf_equip"),
        ("use_full_bus96", "full_bus96"),
        ("use_r0_deck_compiler", "r0_deck_compiler"),
        ("use_simple_deck_pool", "simple_deck_pool"),
        ("use_adt_modes", "adt_modes"),
        ("use_isotropic_96", "isotropic_96"),
        ("use_peri_ln", "peri_ln"),
    ):
        val = getattr(args, arg_name)
        if val is not None:
            setattr(cfg, field_name, bool(val))
    if args.v9_curriculum is not None:
        cfg.v9_curriculum = bool(args.v9_curriculum)
    if args.v9_slice_probs is not None:
        cfg.v9_slice_probs = parse_v9_slice_probs(args.v9_slice_probs)
    if args.schema_version is not None:
        cfg.schema_version = int(args.schema_version)
    elif cfg.arch == "v12":
        cfg.schema_version = 12
    if args.v10_bus_tables is not None:
        cfg.use_v10_bus_tables = bool(args.v10_bus_tables)
    if args.factored_mulligan is not None:
        cfg.use_factored_mulligan = bool(args.factored_mulligan)
    if args.static_sem_v12 is not None:
        cfg.static_sem_v12_path = args.static_sem_v12
    if args.gts_bus_v12 is not None:
        cfg.gts_bus_v12_path = args.gts_bus_v12
    if args.min_char_card_floor is not None:
        cfg.min_char_card_floor = bool(args.min_char_card_floor)
    if args.swiglu:
        cfg.use_relu_sq = False
    elif args.relu_sq:
        cfg.use_relu_sq = True
    if args.simba_proj:
        cfg.simba_proj = True
    if args.imex_rnad:
        cfg.imex_rnad = True
    if args.mg_gae:
        cfg.mg_gae = True
    if args.fp8:
        cfg.fp8 = True
    if args.fp8_recipe is not None:
        cfg.fp8_recipe = args.fp8_recipe
    if args.profile:
        cfg.profile = True

    run_training(cfg)


if __name__ == "__main__":
    main()
