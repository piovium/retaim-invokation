# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Python-only `RetaimNetV12` (`Core-32 + Context-96`, `GLOBAL=148`, `ACTOR_OBS=3220`)
for Probe `12.3` (`AGENTS.md §7.2` gate before any Burn/Metal port).

Architecture mirrors `Arm B` (`Plain Core-32/Ctx-96`, `use_peri_ln=False`, `use_relu_sq=True`,
`use_gts_ir_net=False`, `use_block_attnres=False`, `id_emb(32) + static_sem(64) = 96-d`) plus:
- 0-token `Linear(96 -> d)` bag mean-pools:
  - `my_pile_bag_fc` injected at `tok 30` (`MY_DECK`)
  - `opp_played_bag_fc` injected at `tok 120` (`OPP_DECK`, ctx index `88`)
- `FullBus128Pass` over all `128` tokens (`RESERVED[7]` zero-masked via `ctx_present = 0.0`).
- `#14` Factored Bernoulli `ptr_mulligan` (zero new parameters, fixed-shape `[B, 10]`
  `my_hands[:, :10, :]` + `occ_mask`, explicit zero `b_mull`, safe `clamp_min(1.0)` at `n=0`).
- `#15` Factored 4-way bilinear `ptr_sub_target` (`d -> 32`, reusing `my_chars` / `my_summons`
  keys for the 4 `MULTI_RL_TARGET` skills `17092`, `3130031`, `332010`, `332011`), with
  `sub_mask.sum(-1) == 0` safe bypass before `log_softmax` (zero NaN fwd/bwd).
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from . import _retaim_native as native
from .model import (
    ACTION_SPACE_SIZE,
    ACTIVE_SKILLS_ALL_LEN,
    ACTIVE_SKILLS_TOK_START,
    CHAR_EQUIP_SLOTS,
    EMB_DIM,
    GLOBAL_CLS_TOK_IDX,
    HAND_BANK_FEAT_END,
    HAND_BANK_FEAT_START,
    HEAD_META_DIM,
    HL_NUM_BINS,
    HL_VMAX,
    HL_VMIN,
    INNATE_SKILLS_LEN,
    MY_CHARS_LEN,
    MY_CHARS_TOK_START,
    MY_HANDS_LEN,
    MY_HANDS_TOK_START,
    MY_SUMMONS_LEN,
    MY_SUPPORTS_LEN,
    MY_SUPPORTS_TOK_START,
    NUM_REROLL_PRESETS,
    OPP_CHARS_LEN,
    OPP_CHARS_TOK_START,
    OPP_SUMMONS_LEN,
    OPP_SUMMONS_TOK_START,
    PLAY_TARGETS_PER_CARD,
    PTR_DIM,
    REGISTER_TOK_IDX,
    STATIC_SEM_DIM,
    TOKEN_FEAT_DIM,
    TOKEN_IN_DIM,
    TOTAL_CHARS_LEN,
    VOCAB_SIZE,
    ResReLuSqBlock,
    _compute_dtype,
    _self_attention,
    rms_norm,
)
from .model_v7 import BUS_CHANNELS
from .model_v9 import HybridBlockV9, layer_schedule_v9, radial_soft_cap

ARCH_V12_NAME = "v12.0-probe-12.3"

V12_GLOBAL_FEAT_DIM = 148
V12_CORE_TOKENS = 32
V12_CONTEXT_TOKENS = 96
V12_NUM_ENTITY_TOKENS = 128
V12_TOKEN_FEAT_DIM = TOKEN_FEAT_DIM  # 24
V12_ACTOR_OBS_DIM = V12_GLOBAL_FEAT_DIM + V12_NUM_ENTITY_TOKENS * V12_TOKEN_FEAT_DIM  # 3220
V12_PRIVILEGED_DIM = 96
V12_SAFETENSORS_DIMS_STR = "3220,128,24,122,96,64"
_MULL_ACTIONS = 32
_STATIC_SEM_RECORD_BYTES = 2 + STATIC_SEM_DIM * 4
_GTS_BUS_RECORD_BYTES = 2 + BUS_CHANNELS * 2 * 4


def _build_mull_bits_table() -> torch.Tensor:
    """Deterministic `[5, 32]` bitmask matrix for standard 32-way mulligan (`m = 0..31`)."""
    bits = torch.zeros((5, _MULL_ACTIONS), dtype=torch.float32)
    for i in range(5):
        for m in range(_MULL_ACTIONS):
            if ((m >> i) & 1) != 0:
                bits[i, m] = 1.0
    return bits


def _file_sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_sparse_static_sem_bin(path: Path) -> tuple[torch.Tensor, str]:
    """Load sparse `[u16 vocab_id, 64*f32]` `static_sem_v12.bin` into `[VOCAB_SIZE, 64]` + SHA-256."""
    raw = path.read_bytes()
    if len(raw) % _STATIC_SEM_RECORD_BYTES != 0:
        raise ValueError(
            f"Corrupt static_sem_v12.bin {path}: byte len {len(raw)} not divisible by {_STATIC_SEM_RECORD_BYTES}"
        )
    table = torch.zeros((VOCAB_SIZE, STATIC_SEM_DIM), dtype=torch.float32)
    fmt = f"<H{STATIC_SEM_DIM}f"
    for off in range(0, len(raw), _STATIC_SEM_RECORD_BYTES):
        rec = struct.unpack_from(fmt, raw, off)
        vid = int(rec[0])
        if 0 < vid < VOCAB_SIZE:
            table[vid] = torch.tensor(rec[1:], dtype=torch.float32)
    return table, hashlib.sha256(raw).hexdigest()


def _load_sparse_gts_bus_bin(path: Path) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Load sparse `[u16 vocab_id, 32*f32 prod, 32*f32 cons]` `gts_bus_v12.bin` + SHA-256."""
    raw = path.read_bytes()
    if len(raw) % _GTS_BUS_RECORD_BYTES != 0:
        raise ValueError(
            f"Corrupt gts_bus_v12.bin {path}: byte len {len(raw)} not divisible by {_GTS_BUS_RECORD_BYTES}"
        )
    prod = torch.zeros((VOCAB_SIZE, BUS_CHANNELS), dtype=torch.float32)
    cons = torch.zeros((VOCAB_SIZE, BUS_CHANNELS), dtype=torch.float32)
    fmt = f"<H{BUS_CHANNELS * 2}f"
    for off in range(0, len(raw), _GTS_BUS_RECORD_BYTES):
        rec = struct.unpack_from(fmt, raw, off)
        vid = int(rec[0])
        if 0 < vid < VOCAB_SIZE:
            prod[vid] = torch.tensor(rec[1 : 1 + BUS_CHANNELS], dtype=torch.float32)
            cons[vid] = torch.tensor(rec[1 + BUS_CHANNELS :], dtype=torch.float32)
    return prod, cons, hashlib.sha256(raw).hexdigest()

# Exact Context-96 slot map (mirrors `crates/retaim-core/src/encoder_v12.rs`)
V12_MY_DECK_TOK_IDX = 30
V12_SELECT_CANDS_TOK_START = 32
V12_SELECT_CANDS_LEN = 5
V12_MY_SUMMONS_TOK_START = 37
V12_OPP_SUPPORTS_TOK_START = 41
V12_OPP_ACTIVE_SKILLS_TOK_START = 45
V12_OPP_ACTIVE_SKILLS_LEN = 5
V12_MY_COMBAT_STATUS_TOK_START = 50
V12_OPP_COMBAT_STATUS_TOK_START = 58
V12_MY_CHAR_STATUS_TOK_START = 66
V12_OPP_CHAR_STATUS_TOK_START = 74
V12_CHAR_STATUS_LEN = 8
V12_OPP_KNOWN_HAND_TOK_START = 82
V12_OPP_KNOWN_HAND_LEN = 10
V12_MY_STANDBY_BURSTS_TOK_START = 92
V12_OPP_STANDBY_BURSTS_TOK_START = 94
V12_HISTORY_TOK_START = 96
V12_HISTORY_LEN = 24
V12_OPP_DECK_TOK_IDX = 120
V12_OPP_DECK_CTX_IDX = V12_OPP_DECK_TOK_IDX - V12_CORE_TOKENS  # 88
V12_RESERVED_TOK_START = 121
V12_RESERVED_TOK_LEN = 7

V12_SELECT_CANDS_CTX_START = V12_SELECT_CANDS_TOK_START - V12_CORE_TOKENS  # 0
V12_MY_SUMMONS_CTX_START = V12_MY_SUMMONS_TOK_START - V12_CORE_TOKENS  # 5
V12_PTR_CTX_LEN = V12_SELECT_CANDS_LEN + MY_SUMMONS_LEN  # 9

V12_MY_PILE_BAG_SLOTS = 40
V12_OPP_PLAYED_BAG_SLOTS = 32

# Exact 4 `MULTI_RL_TARGET` skills for `#15` factored 4-way bilinear `ptr_sub_target`:
#   17092  -> my_chars   (Query 52)
#   3130031 -> my_summons (Query 118)
#   332010 -> my_chars   (target_bank::MY_CHARS)
#   332011 -> my_chars   (target_bank::MY_CHARS)
SUB_TARGET_SKILL_IDS: tuple[int, ...] = (17092, 3130031, 332010, 332011)
SUB_TARGET_SLOTS = 4


def build_bus128_prio_feat_v12() -> torch.Tensor:
    """Build deterministic `[128, 3]` `(prio_side, zone_prio, fifo)` table."""
    out = torch.zeros((V12_NUM_ENTITY_TOKENS, 3), dtype=torch.float32)

    def _fill(start: int, length: int, side: float, zone_prio: float, fifo: bool = False) -> None:
        for i in range(length):
            out[start + i, 0] = side
            out[start + i, 1] = zone_prio
            out[start + i, 2] = (i / max(1, length - 1)) if (fifo and length > 1) else 0.0

    _fill(MY_CHARS_TOK_START, MY_CHARS_LEN, 1.0, 1.0, fifo=True)
    _fill(OPP_CHARS_TOK_START, OPP_CHARS_LEN, -1.0, 1.0, fifo=True)
    _fill(MY_HANDS_TOK_START, MY_HANDS_LEN, 1.0, 0.3, fifo=True)
    _fill(ACTIVE_SKILLS_TOK_START, ACTIVE_SKILLS_ALL_LEN, 1.0, 0.9, fifo=True)
    _fill(MY_SUPPORTS_TOK_START, MY_SUPPORTS_LEN, 1.0, 0.6, fifo=True)
    _fill(OPP_SUMMONS_TOK_START, OPP_SUMMONS_LEN, -1.0, 0.5, fifo=True)
    _fill(GLOBAL_CLS_TOK_IDX, 1, 0.0, 0.0)
    _fill(V12_MY_DECK_TOK_IDX, 1, 1.0, 0.1)
    _fill(REGISTER_TOK_IDX, 1, 0.0, 0.0)
    _fill(V12_SELECT_CANDS_TOK_START, V12_SELECT_CANDS_LEN, 1.0, 0.2, fifo=True)
    _fill(V12_MY_SUMMONS_TOK_START, MY_SUMMONS_LEN, 1.0, 0.5, fifo=True)
    _fill(V12_OPP_SUPPORTS_TOK_START, 4, -1.0, 0.6, fifo=True)
    _fill(V12_OPP_ACTIVE_SKILLS_TOK_START, V12_OPP_ACTIVE_SKILLS_LEN, -1.0, 0.85, fifo=True)
    _fill(V12_MY_COMBAT_STATUS_TOK_START, 8, 1.0, 0.75, fifo=True)
    _fill(V12_OPP_COMBAT_STATUS_TOK_START, 8, -1.0, 0.75, fifo=True)
    _fill(V12_MY_CHAR_STATUS_TOK_START, V12_CHAR_STATUS_LEN, 1.0, 0.7, fifo=True)
    _fill(V12_OPP_CHAR_STATUS_TOK_START, V12_CHAR_STATUS_LEN, -1.0, 0.7, fifo=True)
    _fill(V12_OPP_KNOWN_HAND_TOK_START, V12_OPP_KNOWN_HAND_LEN, -1.0, 0.25, fifo=True)
    _fill(V12_MY_STANDBY_BURSTS_TOK_START, 2, 1.0, 0.9, fifo=True)
    _fill(V12_OPP_STANDBY_BURSTS_TOK_START, 2, -1.0, 0.85, fifo=True)
    _fill(V12_HISTORY_TOK_START, V12_HISTORY_LEN, 0.0, -0.2, fifo=True)
    _fill(V12_OPP_DECK_TOK_IDX, 1, -1.0, 0.1)
    # RESERVED[121..128] stay 0.0
    return out


# ---------------------------------------------------------------------------
# `#14` Factored Bernoulli Mulligan helpers (zero dynamic slicing, zero b_mull)
# ---------------------------------------------------------------------------


def _unpack_mulligan_bits(actions_u16_bits: torch.Tensor, slots: int = MY_HANDS_LEN) -> torch.Tensor:
    """Decode integer bitmasks `[B]` into fixed-shape float bits `[B, slots]`."""
    shifts = torch.arange(slots, device=actions_u16_bits.device, dtype=torch.int64)
    return ((actions_u16_bits.long().unsqueeze(-1) >> shifts) & 1).to(torch.float32)


def factored_mulligan_logprob_entropy_kl(
    w_slots: torch.Tensor,
    actions_u16_bits: torch.Tensor,
    occ_mask: torch.Tensor,
    ref_w_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact factored Bernoulli mulligan log-prob, entropy, and optional KL (`ref || cur`).

    Operates on fixed-shape `[B, 10]` tensors with NO dynamic `hand_len` slicing so
    `torch.compile` sees a single static graph. Explicit zero `b_mull` (`p_i = sigmoid(w_i)`).
    Masked sums strictly over occupied slots yield exact `0.0` at `hand_len == 0` (no NaN).

    Args:
        w_slots: `[B, 10]` raw slot logits from `ptr_mulligan(my_hands[:, :10, :])`.
        actions_u16_bits: `[B]` integer bitmask where bit `i` = 1 means redraw slot `i`.
        occ_mask: `[B, 10]` binary/bool occupancy mask (`1` for occupied hand slots).
        ref_w_slots: optional `[B, 10]` reference logits for KL(`ref || cur`).

    Returns:
        `(log_prob [B], entropy [B], kl [B] | None)` in FP32.
    """
    wf = w_slots.float()
    mask = (occ_mask > 0.5).to(torch.float32)
    bits = _unpack_mulligan_bits(actions_u16_bits, slots=wf.shape[-1])

    # log p(bit_i | w_i) = bit_i * log_sigmoid(w_i) + (1 - bit_i) * log_sigmoid(-w_i)
    log_p1 = F.logsigmoid(wf)
    log_p0 = F.logsigmoid(-wf)
    lp_slot = bits * log_p1 + (1.0 - bits) * log_p0
    # Masked sum strictly over occupied slots (safe at n=0 -> 0.0)
    log_prob = (lp_slot * mask).sum(dim=-1)

    p1 = torch.sigmoid(wf)
    p0 = torch.sigmoid(-wf)
    ent_slot = -(p1 * log_p1 + p0 * log_p0)
    entropy = (ent_slot * mask).sum(dim=-1)

    kl: torch.Tensor | None = None
    if ref_w_slots is not None:
        rwf = ref_w_slots.float()
        rp1 = torch.sigmoid(rwf)
        rp0 = torch.sigmoid(-rwf)
        rlog_p1 = F.logsigmoid(rwf)
        rlog_p0 = F.logsigmoid(-rwf)
        kl_slot = rp1 * (rlog_p1 - log_p1) + rp0 * (rlog_p0 - log_p0)
        kl = (kl_slot * mask).sum(dim=-1)

    return log_prob, entropy, kl


def factored_mulligan_sample(
    w_slots: torch.Tensor,
    occ_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent Bernoulli redraw bits `[B]` bitmask + `[B]` exact log-prob."""
    wf = w_slots.float()
    mask = (occ_mask > 0.5).to(torch.float32)
    probs = torch.sigmoid(wf) * mask
    draws = torch.bernoulli(probs, generator=generator) * mask
    shifts = torch.arange(wf.shape[-1], device=wf.device, dtype=torch.int64)
    bitmask = (draws.long() << shifts).sum(dim=-1)
    log_prob, _, _ = factored_mulligan_logprob_entropy_kl(wf, bitmask, mask)
    return bitmask, log_prob


# ---------------------------------------------------------------------------
# `#15` Factored 4-way bilinear `ptr_sub_target` helpers (safe bypass at sum==0)
# ---------------------------------------------------------------------------


def factored_sub_target_logprobs(
    q_sub: torch.Tensor,
    k_sub: torch.Tensor,
    sub_mask: torch.Tensor,
    *,
    ptr_scale: float = 1.0 / math.sqrt(PTR_DIM),
) -> torch.Tensor:
    """Compute safe FP32 4-way sub-target `log_softmax` (`[B, 4]`).

    When `sub_mask.sum(-1) == 0` (no active sub-target prompt), bypasses masked softmax
    by forcing a finite dummy logit at slot `0` and zeroing the output row via `torch.where`
    so BOTH forward AND backward are strictly finite (zero `NaN` / `inf`).
    """
    logits = (torch.bmm(q_sub.unsqueeze(1), k_sub.transpose(1, 2)).squeeze(1) * ptr_scale).float()
    mask_bool = sub_mask > 0.5
    has_any = mask_bool.any(dim=-1, keepdim=True)  # [B, 1]
    # Replace all-false rows with a safe finite slot-0 mask before log_softmax so backward is NaN-free
    dummy_mask = torch.zeros_like(mask_bool)
    dummy_mask[:, 0] = True
    safe_mask = torch.where(has_any, mask_bool, dummy_mask)
    masked_logits = logits.masked_fill(~safe_mask, -1e9)
    lsm = F.log_softmax(masked_logits, dim=-1)
    return torch.where(has_any, lsm, torch.zeros_like(lsm))


def factored_sub_target_logprob_entropy_kl(
    sub_log_probs: torch.Tensor,
    chosen_sub: torch.Tensor,
    sub_mask: torch.Tensor,
    ref_sub_log_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Safe gather, entropy, and KL for `#15` 4-way sub-target (0.0 when `sub_mask.sum(-1) == 0`)."""
    mask_bool = sub_mask > 0.5
    has_any = mask_bool.any(dim=-1)
    safe_idx = chosen_sub.long().clamp(0, sub_log_probs.shape[-1] - 1)
    gathered = sub_log_probs.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
    log_prob = torch.where(has_any, gathered, torch.zeros_like(gathered))

    probs = torch.where(mask_bool, torch.exp(sub_log_probs.clamp_min(-80.0)), torch.zeros_like(sub_log_probs))
    ent_raw = -(probs * torch.where(mask_bool, sub_log_probs, torch.zeros_like(sub_log_probs))).sum(dim=-1)
    entropy = torch.where(has_any, ent_raw, torch.zeros_like(ent_raw))

    kl: torch.Tensor | None = None
    if ref_sub_log_probs is not None:
        rprobs = torch.where(
            mask_bool, torch.exp(ref_sub_log_probs.clamp_min(-80.0)), torch.zeros_like(ref_sub_log_probs)
        )
        diff = torch.where(mask_bool, ref_sub_log_probs - sub_log_probs, torch.zeros_like(sub_log_probs))
        kl_raw = (rprobs * diff).sum(dim=-1)
        kl = torch.where(has_any, kl_raw, torch.zeros_like(kl_raw))

    return log_prob, entropy, kl


# ---------------------------------------------------------------------------
# Full 128-token Sheaf-Bus incidence pass
# ---------------------------------------------------------------------------


class FullBus128Pass(nn.Module):
    """Full `128 -> 32-ch -> Core 32` Bus incidence pass (`RESERVED[7]` masked out)."""

    def __init__(self, d_model: int, bus_channels: int = BUS_CHANNELS) -> None:
        super().__init__()
        d_bus = max(16, d_model // 2)
        self.bus_in = nn.Linear(d_model, d_bus, bias=False)
        self.bus_prio_proj = nn.Linear(3, d_bus, bias=False)
        self.bus_gate = nn.Linear(d_model, bus_channels, bias=True)
        self.bus_out = nn.Linear(d_bus, d_model, bias=False)
        self.inv_scale = 1.0 / math.sqrt(V12_NUM_ENTITY_TOKENS)

    def forward(
        self,
        core: torch.Tensor,            # [B, 32, d]
        ctx_tok: torch.Tensor,         # [B, 96, d]
        all_vocab_ids: torch.Tensor,   # [B, 128]
        all_present: torch.Tensor,     # [B, 128, 1]
        bus_prod_table: torch.Tensor,  # [V, K]
        bus_cons_table: torch.Tensor,  # [V, K]
        prio_feat: torch.Tensor,       # [128, 3]
    ) -> torch.Tensor:
        dtype = core.dtype
        v_max = bus_prod_table.shape[0] - 1
        core_ids = all_vocab_ids[:, :V12_CORE_TOKENS].clamp(0, v_max)
        ctx_ids = all_vocab_ids[:, V12_CORE_TOKENS:V12_NUM_ENTITY_TOKENS].clamp(0, v_max)
        p_core = F.embedding(core_ids, bus_prod_table).to(dtype) * all_present[:, :V12_CORE_TOKENS, :]
        p_ctx = F.embedding(ctx_ids, bus_prod_table).to(dtype) * all_present[:, V12_CORE_TOKENS:, :]
        c_core = F.embedding(core_ids, bus_cons_table).to(dtype) * all_present[:, :V12_CORE_TOKENS, :]

        h_core = rms_norm(core)
        h_ctx = rms_norm(ctx_tok)
        prio = self.bus_prio_proj(prio_feat.to(dtype=dtype, device=core.device)).unsqueeze(0)
        v_prod_core = self.bus_in(h_core) + prio[:, :V12_CORE_TOKENS, :]
        v_prod_ctx = self.bus_in(h_ctx) + prio[:, V12_CORE_TOKENS:, :]

        bus_state = (
            torch.bmm(p_core.transpose(1, 2), v_prod_core)
            + torch.bmm(p_ctx.transpose(1, 2), v_prod_ctx)
        ) * self.inv_scale
        gate = torch.sigmoid(self.bus_gate(h_core))
        bus_read = torch.bmm(c_core * gate, bus_state)
        return core + self.bus_out(bus_read)


# ---------------------------------------------------------------------------
# `RetaimNetV12Config` & `RetaimNetV12` (Arm B + 0-token bags + #14 + #15)
# ---------------------------------------------------------------------------


class ForwardV12Out(NamedTuple):
    """Structured output for Probe `12.3` `RetaimNetV12`."""

    log_probs: torch.Tensor            # [B, 122] FP32
    mull_w_slots: torch.Tensor         # [B, 10]  FP32 (raw #14 Bernoulli logits, zero b_mull)
    sub_target_log_probs: torch.Tensor # [B, 4]   FP32 (safe #15 4-way log_softmax)
    v_oracle_logits: torch.Tensor      # [B, 31]  FP32
    oracle_win_logit: torch.Tensor     # [B]      FP32
    p_win_logit: torch.Tensor          # [B]      FP32
    belief_pred: torch.Tensor          # [B, priv_dim] FP32
    aux_eor_hp: torch.Tensor           # [B]      FP32
    aux_eor_ko: torch.Tensor           # [B, 2]   FP32
    aux_char_surv: torch.Tensor        # [B, 6]   FP32


@dataclass(frozen=True)
class RetaimNetV12Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 8
    use_relu_sq: bool = True
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    attn_backend: str = "hybrid"
    use_full_bus128: bool = True
    bus_channels: int = BUS_CHANNELS
    id_soft_cap_radius: float = 1.5
    privileged_dim: int = V12_PRIVILEGED_DIM
    use_peri_ln: bool = False  # Arm B: False
    schema_version: int = 12
    # Probe 12.3 isolation gate:
    # - `False` (default for Probe 12.3): standard 32-way 5-slot mulligan on `logits_122[:, 68:100]`
    #   (1-to-1 compatible with `PyBatchEnv` 122-action PPO so 12.3 isolates v12 schema cleanly).
    # - `True`: `#14` fixed-shape `[B, 10]` factored Bernoulli mulligan (zero `b_mull`, zeroed
    #   placeholder in `logits_122[:, 68:100]`).
    use_factored_mulligan: bool = False
    # Optional staging sidecar paths for `static_sem_v12.bin` / `gts_bus_v12.bin`
    # (never touches `crates/retaim-core/src/v2/generated/`; defaults to embedded v10 tables).
    static_sem_v12_path: str | None = None
    gts_bus_v12_path: str | None = None

    def metadata_dict(
        self,
        *,
        sem_table_source: str = "embedded_v10",
        bus_table_source: str = "embedded_v10",
        sem_table_sha256: str = "",
        bus_table_sha256: str = "",
    ) -> dict[str, str]:
        return {
            "arch": ARCH_V12_NAME,
            "schema_version": str(self.schema_version),
            "dims": (
                f"{V12_ACTOR_OBS_DIM},{V12_NUM_ENTITY_TOKENS},{V12_TOKEN_FEAT_DIM},"
                f"{ACTION_SPACE_SIZE},{self.privileged_dim},{STATIC_SEM_DIM}"
            ),
            "d_model": str(self.d_model),
            "n_heads": str(self.n_heads),
            "n_layers": str(self.n_layers),
            "use_relu_sq": "true" if self.use_relu_sq else "false",
            "ffn_mult": str(self.ffn_mult),
            "actor_h3_blocks": str(self.actor_h3_blocks),
            "critic_h3_blocks": str(self.critic_h3_blocks),
            "use_peri_ln": "true" if self.use_peri_ln else "false",
            "use_full_bus128": "true" if self.use_full_bus128 else "false",
            "bus_channels": str(self.bus_channels),
            "id_soft_cap_radius": str(self.id_soft_cap_radius),
            "privileged_dim": str(self.privileged_dim),
            "factored_mulligan": "true" if self.use_factored_mulligan else "false",
            "factored_sub_target": "true",
            "sem_table_source": sem_table_source,
            "bus_table_source": bus_table_source,
            "sem_table_sha256": sem_table_sha256,
            "bus_table_sha256": bus_table_sha256,
            "weight_layout": "pytorch",
        }


class RetaimNetV12(nn.Module):
    """Python-only `RetaimNetV12` (`Arm B` `Core-32/Ctx-96` + 0-token bags + `#14` + `#15`)."""

    def __init__(self, cfg: RetaimNetV12Config | None = None) -> None:
        super().__init__()
        cfg = cfg or RetaimNetV12Config()
        if cfg.n_layers < 1:
            raise ValueError(f"RetaimNetV12 requires n_layers >= 1, got {cfg.n_layers}")
        if cfg.d_model % max(1, cfg.n_heads) != 0:
            raise ValueError(f"d_model={cfg.d_model} must be divisible by n_heads={cfg.n_heads}")
        self.cfg = cfg
        d = cfg.d_model
        n_heads = cfg.n_heads
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ptr_scale = 1.0 / math.sqrt(PTR_DIM)

        # Non-persistent engine LUT buffers (optional v12 sidecar bins, else embedded v10/v9 tables)
        dense_lut = torch.tensor(native.dense_to_vocab_lut(), dtype=torch.long)
        sem_path_raw = cfg.static_sem_v12_path or os.environ.get("RETAIM_V12_STATIC_SEM_BIN")
        if sem_path_raw:
            sem_p = Path(sem_path_raw)
            if not sem_p.exists():
                raise FileNotFoundError(f"static_sem_v12.bin not found: {sem_p}")
            static_sem, self.sem_table_sha256 = _load_sparse_static_sem_bin(sem_p)
            self.sem_table_source = f"sidecar:{sem_p.name}"
        elif hasattr(native, "static_sem_v10_table"):
            static_sem = torch.tensor(native.static_sem_v10_table(), dtype=torch.float32).view(
                VOCAB_SIZE, STATIC_SEM_DIM
            )
            self.sem_table_source = "embedded_v10"
            self.sem_table_sha256 = ""
        else:
            static_sem = torch.tensor(native.static_sem_table(), dtype=torch.float32).view(
                VOCAB_SIZE, STATIC_SEM_DIM
            )
            self.sem_table_source = "embedded_v6"
            self.sem_table_sha256 = ""
        self.register_buffer("dense_to_vocab", dense_lut, persistent=False)
        self.register_buffer("static_sem", static_sem, persistent=False)
        self.register_buffer("bus128_prio_feat", build_bus128_prio_feat_v12(), persistent=False)
        self.register_buffer("mull_bits", _build_mull_bits_table(), persistent=False)
        self.register_buffer(
            "hl_centers",
            torch.linspace(HL_VMIN, HL_VMAX, HL_NUM_BINS, dtype=torch.float32),
            persistent=False,
        )
        bus_path_raw = cfg.gts_bus_v12_path or os.environ.get("RETAIM_V12_GTS_BUS_BIN")
        if bus_path_raw:
            bus_p = Path(bus_path_raw)
            if not bus_p.exists():
                raise FileNotFoundError(f"gts_bus_v12.bin not found: {bus_p}")
            bus_prod_t, bus_cons_t, self.bus_table_sha256 = _load_sparse_gts_bus_bin(bus_p)
            self.bus_table_source = f"sidecar:{bus_p.name}"
        elif hasattr(native, "gts_bus_v10_tables"):
            raw_prod, raw_cons = native.gts_bus_v10_tables()
            bus_prod_t = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            bus_cons_t = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            self.bus_table_source = "embedded_v10"
            self.bus_table_sha256 = ""
        elif hasattr(native, "gts_bus_v9_tables"):
            raw_prod, raw_cons = native.gts_bus_v9_tables()
            bus_prod_t = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            bus_cons_t = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            self.bus_table_source = "embedded_v9"
            self.bus_table_sha256 = ""
        else:
            raw_prod, raw_cons = native.gts_bus_tables()
            bus_prod_t = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            bus_cons_t = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            self.bus_table_source = "embedded_v7"
            self.bus_table_sha256 = ""
        self.register_buffer("bus_prod", bus_prod_t, persistent=False)
        self.register_buffer("bus_cons", bus_cons_t, persistent=False)

        # Frozen semantic table (Arm B: `use_gts_ir_net=False`)
        self.gts_sem = nn.Embedding(VOCAB_SIZE, STATIC_SEM_DIM)
        self.gts_sem.weight.requires_grad_(False)
        with torch.no_grad():
            self.gts_sem.weight.copy_(static_sem)

        # Shared token ID embedding (32-d) + equipment slot emb
        self.id_emb = nn.Embedding(cfg.vocab_size, EMB_DIM)
        self.equip_slot_emb = nn.Embedding(4, EMB_DIM)
        nn.init.normal_(self.id_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()

        self.char_equip_fc = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=False)

        # 0-token `Linear(96 -> d)` bag mean-pools (injected at tok 30 & tok 120!)
        self.my_pile_bag_fc = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=False)
        self.opp_played_bag_fc = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=False)
        nn.init.normal_(self.my_pile_bag_fc.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.opp_played_bag_fc.weight, mean=0.0, std=0.02)

        self.full_bus128: FullBus128Pass | None = (
            FullBus128Pass(d, cfg.bus_channels) if cfg.use_full_bus128 else None
        )

        self.global_fc = nn.Linear(V12_GLOBAL_FEAT_DIM, d, bias=True)
        self.token_fc = nn.Linear(TOKEN_IN_DIM, d, bias=False)
        self.core_pos_emb = nn.Embedding(V12_CORE_TOKENS, d)
        self.ctx_pos_emb = nn.Embedding(V12_CONTEXT_TOKENS, d)
        self.cross_kv = nn.Linear(d, d * 2, bias=False)
        nn.init.normal_(self.core_pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.ctx_pos_emb.weight, mean=0.0, std=0.02)

        block_sched = [layer_schedule_v9(i, cfg.n_layers) for i in range(cfg.n_layers)]
        self.blocks = nn.ModuleList(
            [
                HybridBlockV9(
                    d=d,
                    n_heads=n_heads,
                    use_relu_sq=cfg.use_relu_sq,
                    ffn_mult=cfg.ffn_mult,
                    has_cross=block_sched[i][0],
                    has_self=block_sched[i][1],
                    attn_backend=cfg.attn_backend,
                    use_peri_ln=cfg.use_peri_ln,
                )
                for i in range(cfg.n_layers)
            ]
        )

        self.ptr_ctx_q = nn.Linear(d, d, bias=False)
        self.ptr_ctx_gate = nn.Linear(d, n_heads, bias=False)
        self.ptr_ctx_o = nn.Linear(d, d, bias=False)
        self.ctx_fc = nn.Linear(d * 3, d, bias=True)

        self.actor_h3 = nn.ModuleList([ResReLuSqBlock(d, d * 2) for _ in range(cfg.actor_h3_blocks)])
        self.critic_h3 = nn.ModuleList([ResReLuSqBlock(d, d * 2) for _ in range(cfg.critic_h3_blocks)])

        # Policy pointers (122 action space kept intact for non-SwitchHands)
        self.ptr_switch = nn.Linear(d, 1, bias=False)
        self.ptr_skill = nn.Linear(d, 1, bias=False)
        self.ptr_card_q = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_hand_scalars = nn.Linear(d, 2, bias=False)
        self.ptr_my_char_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_opp_char_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_my_supp_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_my_summ_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_opp_summ_k = nn.Linear(d, PTR_DIM, bias=False)
        # `#14` zero-new-param factored Bernoulli mulligan head (reuses `ptr_mulligan`, drops `b_mull`)
        self.ptr_mulligan = nn.Linear(d, 1, bias=False)
        # `#15` factored 4-way bilinear sub-target query (`d -> 32`, reuses `my_chars` / `my_summons` keys!)
        self.ptr_sub_target_q = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_select_q = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_select_k = nn.Linear(d, PTR_DIM, bias=False)
        # Keeps `HEAD_META_DIM` (23) shape for `v9` state-dict weight-name compatibility;
        # row `1` (`b_mull`) is intentionally bypassed on the `#14` factored Bernoulli mulligan path
        # (exempt from dead-grad checks when training Probe `12.3`).
        self.head_meta = nn.Linear(d, HEAD_META_DIM, bias=True)

        # Value & belief heads
        d_pwin = max(1, d // 2)
        self.pwin_fc1 = nn.Linear(d, d_pwin, bias=True)
        self.pwin_fc2 = nn.Linear(d_pwin, 1, bias=True)
        self.belief_fc1 = nn.Linear(d, d, bias=True)
        self.belief_fc2 = nn.Linear(d, cfg.privileged_dim, bias=True)
        self.critic_fc1 = nn.Linear(d + cfg.privileged_dim, d, bias=True)
        self.critic_hl = nn.Linear(d, HL_NUM_BINS, bias=True)
        self.critic_win = nn.Linear(d, 1, bias=True)
        self.aux_eor_hp = nn.Linear(d, 1, bias=True)
        self.aux_eor_ko = nn.Linear(d, 2, bias=True)
        self.aux_char_surv = nn.Linear(d, 6, bias=True)

    def remap_dense_ids(self, dense_ids: torch.Tensor) -> torch.Tensor:
        clamped = dense_ids.long().clamp(0, native.DENSE_VOCAB_SIZE - 1)
        return F.embedding(clamped, self.dense_to_vocab.unsqueeze(1)).squeeze(-1)

    def _embed_ids(self, mapped_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        ids = mapped_ids.clamp(0, self.cfg.vocab_size - 1)
        emb = self.id_emb(ids)
        if self.cfg.id_soft_cap_radius > 0.0:
            emb = radial_soft_cap(emb, self.cfg.id_soft_cap_radius)
        return emb.to(target_dtype) if emb.dtype != target_dtype else emb

    def _lookup_sem(self, mapped_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        ids = mapped_ids.clamp(0, self.gts_sem.weight.shape[0] - 1)
        sem = F.embedding(ids, self.gts_sem.weight)
        return sem.to(target_dtype) if sem.dtype != target_dtype else sem

    def _pool_bag(
        self,
        bag_dense_ids: torch.Tensor | None,
        proj: nn.Linear,
        *,
        bsz: int,
        device: torch.device,
        w_dtype: torch.dtype,
    ) -> torch.Tensor:
        if bag_dense_ids is None:
            return torch.zeros((bsz, self.cfg.d_model), device=device, dtype=w_dtype)
        mapped = self.remap_dense_ids(bag_dense_ids)
        pres = (mapped > 0).to(w_dtype).unsqueeze(-1)
        has_any = (pres.sum(dim=1) > 0.5).to(w_dtype)
        cat = torch.cat((self._embed_ids(mapped, w_dtype), self._lookup_sem(mapped, w_dtype)), dim=-1)
        mean = (cat * pres).sum(dim=1) / pres.sum(dim=1).clamp_min(1.0)
        return proj(mean) * has_any

    def forward(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        critic_priv: torch.Tensor | None = None,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        sub_target_mask: torch.Tensor | None = None,
        sub_target_use_summons: torch.Tensor | None = None,
    ) -> ForwardV12Out:
        """Full forward pass for Probe `12.3`.

        Args:
            actor_obs: `[B, 3220]`
            token_ids: `[B, 128]` dense encoder IDs
            char_equip_ids: `[B, 24]` dense encoder IDs
            action_mask: `[B, 122]` float mask (1 = legal)
            critic_priv: optional `[B, 96]` privileged features
            my_pile_bag_ids: optional `[B, <=40]` dense IDs injected into `tok 30` (`MY_DECK`)
            opp_played_bag_ids: optional `[B, <=32]` dense IDs injected into `tok 120` (`OPP_DECK`)
            sub_target_mask: optional `[B, 4]` mask for `#15` 4-way sub-target
            sub_target_use_summons: optional `[B]` bool (`True` -> `my_summons`, `False` -> `my_chars` + pad 0)
        """
        bsz = actor_obs.shape[0]
        w_dtype = _compute_dtype(actor_obs, self.token_fc.weight)
        obs = actor_obs.to(w_dtype) if actor_obs.dtype != w_dtype else actor_obs

        eq_present_4d = (char_equip_ids > 0).to(w_dtype).view(bsz, TOTAL_CHARS_LEN, 4, 1)
        raw_ids_all = torch.cat((token_ids, char_equip_ids), dim=1)  # [B, 152]
        raw_mapped_all = self.remap_dense_ids(raw_ids_all)
        tok_vocab_ids = raw_mapped_all[:, :V12_NUM_ENTITY_TOKENS]

        g_feat = obs[:, :V12_GLOBAL_FEAT_DIM]
        t_feat = obs[:, V12_GLOBAL_FEAT_DIM : V12_ACTOR_OBS_DIM].view(
            bsz, V12_NUM_ENTITY_TOKENS, V12_TOKEN_FEAT_DIM
        )
        core_live = (t_feat[:, :REGISTER_TOK_IDX, 0:1] >= 0.5).to(w_dtype)
        all_present = (t_feat[:, :, 0:1] >= 0.5).to(w_dtype)
        ctx_present = t_feat[:, V12_CORE_TOKENS:V12_NUM_ENTITY_TOKENS, 0]
        mask_scale = 1e4 if w_dtype == torch.float16 else 1e9
        ctx_bias = ((ctx_present < 0.5).to(w_dtype) * (-mask_scale)).view(
            bsz, 1, 1, V12_CONTEXT_TOKENS
        ).contiguous()
        hand_bank_oh = t_feat[
            :, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, HAND_BANK_FEAT_START:HAND_BANK_FEAT_END
        ]

        g_proj = F.silu(rms_norm(self.global_fc(g_feat)))
        emb_all = self._embed_ids(raw_mapped_all, w_dtype)
        sem_all = self._lookup_sem(raw_mapped_all, w_dtype)
        id_vec = emb_all[:, :V12_NUM_ENTITY_TOKENS, :]
        sem_vec = sem_all[:, :V12_NUM_ENTITY_TOKENS, :]
        eq_vec = emb_all[:, V12_NUM_ENTITY_TOKENS : V12_NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :]
        eq_sem = sem_all[:, V12_NUM_ENTITY_TOKENS : V12_NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :]

        t_in = torch.cat((t_feat, id_vec, sem_vec), dim=2)
        e_tok_raw = F.silu(rms_norm(self.token_fc(t_in)))

        eq_vec_4d = eq_vec.view(bsz, TOTAL_CHARS_LEN, 4, EMB_DIM)
        eq_sem_4d = eq_sem.view(bsz, TOTAL_CHARS_LEN, 4, STATIC_SEM_DIM)
        slot_vec = self.equip_slot_emb.weight.to(w_dtype).view(1, 1, 4, EMB_DIM)
        eq_cat = torch.cat((eq_vec_4d + slot_vec, eq_sem_4d), dim=-1) * eq_present_4d
        eq_mean = eq_cat.sum(dim=2) / eq_present_4d.sum(dim=2).clamp_min(1.0)
        chars_fused = e_tok_raw[:, :TOTAL_CHARS_LEN, :] + self.char_equip_fc(eq_mean)

        core = torch.cat((chars_fused, e_tok_raw[:, TOTAL_CHARS_LEN:V12_CORE_TOKENS, :]), dim=1)
        core = core + self.core_pos_emb.weight.to(w_dtype).unsqueeze(0) + g_proj.unsqueeze(1)
        ctx_tok = (
            e_tok_raw[:, V12_CORE_TOKENS:V12_NUM_ENTITY_TOKENS, :]
            + self.ctx_pos_emb.weight.to(w_dtype).unsqueeze(0)
        )

        # Inject 0-token bags at tok 30 (`MY_DECK`) and tok 120 (`OPP_DECK`, ctx idx 88)
        z_my_pile = self._pool_bag(
            my_pile_bag_ids, self.my_pile_bag_fc, bsz=bsz, device=core.device, w_dtype=w_dtype
        )
        z_opp_played = self._pool_bag(
            opp_played_bag_ids, self.opp_played_bag_fc, bsz=bsz, device=core.device, w_dtype=w_dtype
        )
        core = torch.cat(
            (
                core[:, :V12_MY_DECK_TOK_IDX],
                core[:, V12_MY_DECK_TOK_IDX : V12_MY_DECK_TOK_IDX + 1] + z_my_pile.unsqueeze(1),
                core[:, REGISTER_TOK_IDX : REGISTER_TOK_IDX + 1],
            ),
            dim=1,
        )
        ctx_tok = torch.cat(
            (
                ctx_tok[:, :V12_OPP_DECK_CTX_IDX],
                ctx_tok[:, V12_OPP_DECK_CTX_IDX : V12_OPP_DECK_CTX_IDX + 1] + z_opp_played.unsqueeze(1),
                ctx_tok[:, V12_OPP_DECK_CTX_IDX + 1 :],
            ),
            dim=1,
        )

        if self.full_bus128 is not None:
            core = self.full_bus128(
                core, ctx_tok, tok_vocab_ids, all_present, self.bus_prod, self.bus_cons, self.bus128_prio_feat
            )

        # Shared Context-96 K/V
        kc_raw, vc_raw = self.cross_kv(rms_norm(ctx_tok)).chunk(2, dim=-1)
        k_ctx = rms_norm(kc_raw.view(bsz, V12_CONTEXT_TOKENS, self.n_heads, self.head_dim)).transpose(1, 2)
        v_ctx = vc_raw.view(bsz, V12_CONTEXT_TOKENS, self.n_heads, self.head_dim).transpose(1, 2)

        last_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        n_blocks = len(self.blocks)
        for i, blk in enumerate(self.blocks):
            core, kv_opt = blk(
                core, k_ctx, v_ctx, ctx_bias, return_kv=(i + 1 == n_blocks), ffn_mod=None
            )
            if kv_opt is not None:
                last_self_kv = kv_opt
        assert last_self_kv is not None
        k_last, v_last = last_self_kv

        d = core.shape[-1]
        ptr_ctx_raw = ctx_tok[:, :V12_PTR_CTX_LEN, :]
        h_p = rms_norm(ptr_ctx_raw)
        q_p = rms_norm(self.ptr_ctx_q(h_p).view(bsz, V12_PTR_CTX_LEN, self.n_heads, self.head_dim)).transpose(1, 2)
        p_out = _self_attention(q_p, k_last, v_last, self.cfg.attn_backend).transpose(1, 2)
        p_gate = torch.sigmoid(self.ptr_ctx_gate(h_p)).unsqueeze(-1)
        ptr_ctx = ptr_ctx_raw + self.ptr_ctx_o((p_out * p_gate).reshape(bsz, V12_PTR_CTX_LEN, d))

        cls_tok = core[:, GLOBAL_CLS_TOK_IDX, :]
        core_mean = (core[:, :REGISTER_TOK_IDX, :] * core_live).sum(dim=1) / core_live.sum(dim=1).clamp_min(1.0)
        ctx = F.silu(rms_norm(self.ctx_fc(torch.cat((cls_tok, core_mean, g_proj), dim=1))))
        ctx_h3 = ctx
        for blk in self.actor_h3:
            ctx_h3 = blk(ctx_h3)

        my_chars = core[:, MY_CHARS_TOK_START : MY_CHARS_TOK_START + MY_CHARS_LEN, :]
        opp_chars = core[:, OPP_CHARS_TOK_START : OPP_CHARS_TOK_START + OPP_CHARS_LEN, :]
        my_hands = core[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, :]
        active_skills = core[:, ACTIVE_SKILLS_TOK_START : ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN, :]
        my_supports = core[:, MY_SUPPORTS_TOK_START : MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN, :]
        opp_summons = core[:, OPP_SUMMONS_TOK_START : OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN, :]
        select_cands = ptr_ctx[:, V12_SELECT_CANDS_CTX_START : V12_SELECT_CANDS_CTX_START + V12_SELECT_CANDS_LEN, :]
        my_summons = ptr_ctx[:, V12_MY_SUMMONS_CTX_START : V12_MY_SUMMONS_CTX_START + MY_SUMMONS_LEN, :]

        sw_logits = self.ptr_switch(my_chars).squeeze(-1)
        skill_all = self.ptr_skill(active_skills).squeeze(-1)
        skill_logits = skill_all[:, :INNATE_SKILLS_LEN]
        tech_logit = skill_all[:, INNATE_SKILLS_LEN:]

        hand_scalars = self.ptr_hand_scalars(my_hands)
        play_notarget = hand_scalars[:, :, 0:1]
        tune_logits = hand_scalars[:, :, 1]

        q_card = self.ptr_card_q(my_hands)
        k_my_char = self.ptr_my_char_k(my_chars)
        k_my_summ = self.ptr_my_summ_k(my_summons)
        zeros_1 = torch.zeros((bsz, 1, PTR_DIM), device=q_card.device, dtype=q_card.dtype)
        k_my_char_4 = torch.cat((k_my_char, zeros_1), dim=1)
        k_all = torch.cat(
            (
                k_my_char_4,
                torch.cat((self.ptr_opp_char_k(opp_chars), zeros_1), dim=1),
                self.ptr_my_supp_k(my_supports),
                k_my_summ,
                self.ptr_opp_summ_k(opp_summons),
            ),
            dim=1,
        )
        s_all = (torch.bmm(q_card, k_all.transpose(1, 2)) * self.ptr_scale).view(
            bsz, MY_HANDS_LEN, 5, 4
        )
        hb = hand_bank_oh.to(w_dtype) if hand_bank_oh.dtype != w_dtype else hand_bank_oh
        play_logits = torch.cat((play_notarget, (s_all * hb.unsqueeze(-1)).sum(dim=2)), dim=2).reshape(
            bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD
        )

        head_meta = self.head_meta(ctx_h3)
        declare_end_logit = head_meta[:, 0:1]
        # `#14` fixed-shape `[B, 10]` factored Bernoulli logits (always computed; explicit zero `b_mull`).
        mull_w_slots_w = self.ptr_mulligan(my_hands[:, :MY_HANDS_LEN, :]).squeeze(-1)
        mull_w_slots = mull_w_slots_w.float()
        if self.cfg.use_factored_mulligan:
            # `#14` path: `head_meta[:, 1:2]` is intentionally bypassed and carries zero gradient by design.
            mulligan_logits = torch.zeros(
                (bsz, _MULL_ACTIONS), device=declare_end_logit.device, dtype=declare_end_logit.dtype
            )
        else:
            # Standard Probe 12.3 path: 32-way 5-slot mulligan on `logits_122[:, 68:100]`
            mulligan_logits = (
                torch.matmul(mull_w_slots_w[:, :5], self.mull_bits.to(mull_w_slots_w.dtype))
                + head_meta[:, 1:2]
            )
        reroll_logits = head_meta[:, 2 : 2 + NUM_REROLL_PRESETS]
        sel_q = self.ptr_select_q(ctx_h3).unsqueeze(1)
        sel_k = self.ptr_select_k(select_cands)
        select_logits = (
            torch.bmm(sel_q, sel_k.transpose(1, 2)) * self.ptr_scale
        ).squeeze(1) + head_meta[:, 2 + NUM_REROLL_PRESETS : 2 + NUM_REROLL_PRESETS + V12_SELECT_CANDS_LEN]

        logits_122 = torch.cat(
            (
                sw_logits,
                skill_logits,
                play_logits,
                tune_logits,
                declare_end_logit,
                mulligan_logits,
                reroll_logits,
                select_logits,
                tech_logit,
            ),
            dim=1,
        ).float()
        log_probs = F.log_softmax(logits_122 + (action_mask.float() - 1.0) * 1e9, dim=1)

        # `#15` Factored 4-way bilinear `ptr_sub_target` (reuses `my_chars` / `my_summons` keys!)
        q_sub = self.ptr_sub_target_q(ctx_h3)
        if sub_target_use_summons is not None:
            use_summ = sub_target_use_summons.view(bsz, 1, 1)
            k_sub = torch.where(use_summ, k_my_summ, k_my_char_4)
        else:
            k_sub = k_my_char_4
        if sub_target_mask is None:
            sub_target_mask = torch.zeros((bsz, SUB_TARGET_SLOTS), device=q_sub.device, dtype=torch.float32)
        sub_target_log_probs = factored_sub_target_logprobs(
            q_sub, k_sub, sub_target_mask, ptr_scale=self.ptr_scale
        )

        # Value & belief heads
        p_win_logit = self.pwin_fc2(F.silu(rms_norm(self.pwin_fc1(ctx_h3)))).squeeze(-1).float()
        belief_pred = self.belief_fc2(F.silu(rms_norm(self.belief_fc1(ctx_h3)))).float()
        pv = (
            critic_priv.to(ctx.dtype)
            if critic_priv is not None
            else torch.zeros((bsz, self.cfg.privileged_dim), device=ctx.device, dtype=ctx.dtype)
        )
        v_h = F.silu(rms_norm(self.critic_fc1(torch.cat((ctx, pv), dim=1))))
        for blk in self.critic_h3:
            v_h = blk(v_h)
        v_oracle_logits = self.critic_hl(v_h).float()
        oracle_win_logit = self.critic_win(v_h).squeeze(-1).float()

        return ForwardV12Out(
            log_probs=log_probs,
            mull_w_slots=mull_w_slots,
            sub_target_log_probs=sub_target_log_probs,
            v_oracle_logits=v_oracle_logits,
            oracle_win_logit=oracle_win_logit,
            p_win_logit=p_win_logit,
            belief_pred=belief_pred,
            aux_eor_hp=self.aux_eor_hp(ctx).squeeze(-1).float(),
            aux_eor_ko=self.aux_eor_ko(ctx).float(),
            aux_char_surv=self.aux_char_surv(ctx).float(),
        )

    def _v_oracle_expected(self, v_oracle_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(v_oracle_logits.float(), dim=-1)
        return (probs * self.hl_centers.to(device=probs.device, dtype=torch.float32)).sum(dim=-1)

    def forward_all(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        sub_target_mask: torch.Tensor | None = None,
        sub_target_use_summons: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> ForwardV12Out:
        return self.forward(
            actor_obs,
            token_ids,
            char_equip_ids,
            action_mask,
            critic_priv,
            my_pile_bag_ids=my_pile_bag_ids,
            opp_played_bag_ids=opp_played_bag_ids,
            sub_target_mask=sub_target_mask,
            sub_target_use_summons=sub_target_use_summons,
        )

    def forward_policy(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward(
            actor_obs,
            token_ids,
            char_equip_ids,
            action_mask,
            critic_priv=None,
            my_pile_bag_ids=my_pile_bag_ids,
            opp_played_bag_ids=opp_played_bag_ids,
        )
        return out.log_probs, out.p_win_logit

    def forward_search(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lp, p_win_logit = self.forward_policy(
            actor_obs,
            token_ids,
            char_equip_ids,
            action_mask,
            my_pile_bag_ids=my_pile_bag_ids,
            opp_played_bag_ids=opp_played_bag_ids,
        )
        v_pub = (2.0 * torch.sigmoid(p_win_logit) - 1.0).float()
        return lp, v_pub

    def forward_rollout(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward(
            actor_obs,
            token_ids,
            char_equip_ids,
            action_mask,
            critic_priv,
            my_pile_bag_ids=my_pile_bag_ids,
            opp_played_bag_ids=opp_played_bag_ids,
        )
        return out.log_probs, self._v_oracle_expected(out.v_oracle_logits), torch.sigmoid(out.p_win_logit)

    def forward_bootstrap(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = actor_obs.shape[0]
        dummy_mask = torch.ones((bsz, ACTION_SPACE_SIZE), device=actor_obs.device, dtype=torch.float32)
        out = self.forward(
            actor_obs,
            token_ids,
            char_equip_ids,
            dummy_mask,
            critic_priv,
            my_pile_bag_ids=my_pile_bag_ids,
            opp_played_bag_ids=opp_played_bag_ids,
        )
        return self._v_oracle_expected(out.v_oracle_logits), torch.sigmoid(out.p_win_logit)

    def forward_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        *,
        my_pile_bag_ids: torch.Tensor | None = None,
        opp_played_bag_ids: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = actor_obs.shape[0]
        dummy_mask = torch.ones((bsz, ACTION_SPACE_SIZE), device=actor_obs.device, dtype=torch.float32)
        out = self.forward(
            actor_obs,
            token_ids,
            char_equip_ids,
            dummy_mask,
            critic_priv,
            my_pile_bag_ids=my_pile_bag_ids,
            opp_played_bag_ids=opp_played_bag_ids,
        )
        return out.oracle_win_logit, out.p_win_logit


def _expected_table_identity(
    path_raw: str | None,
    *,
    fallback_embedded: str,
) -> tuple[str, str]:
    if path_raw:
        p = Path(path_raw)
        if not p.exists():
            raise FileNotFoundError(f"v12 sidecar table not found: {p}")
        return f"sidecar:{p.name}", _file_sha256_hex(p)
    return fallback_embedded, ""


def export_safetensors_v12(
    model_or_sd: RetaimNetV12 | dict[str, torch.Tensor],
    path: str | Path,
    cfg: RetaimNetV12Config,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, str]:
    """Atomically export Python-only `RetaimNetV12` checkpoint with fail-closed metadata."""
    from safetensors.torch import save_file

    if isinstance(model_or_sd, RetaimNetV12):
        sd_raw = {k: v for k, v in model_or_sd.named_parameters()}
        sem_src = model_or_sd.sem_table_source
        bus_src = model_or_sd.bus_table_source
        sem_sha = model_or_sd.sem_table_sha256
        bus_sha = model_or_sd.bus_table_sha256
    else:
        sd_raw = model_or_sd
        sem_path_raw = cfg.static_sem_v12_path or os.environ.get("RETAIM_V12_STATIC_SEM_BIN")
        bus_path_raw = cfg.gts_bus_v12_path or os.environ.get("RETAIM_V12_GTS_BUS_BIN")
        sem_src, sem_sha = _expected_table_identity(sem_path_raw, fallback_embedded="embedded_v10")
        bus_src, bus_sha = _expected_table_identity(bus_path_raw, fallback_embedded="embedded_v10")
    tensors = {
        k: v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in sd_raw.items()
    }
    meta = cfg.metadata_dict(
        sem_table_source=sem_src,
        bus_table_source=bus_src,
        sem_table_sha256=sem_sha,
        bus_table_sha256=bus_sha,
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, p)
    return meta


def load_and_verify_safetensors_v12(
    path: str | Path,
    cfg: RetaimNetV12Config,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load and fail-closed verify a Python-only `RetaimNetV12` `.safetensors` checkpoint."""
    from safetensors import safe_open

    p = str(path)
    sem_path_raw = cfg.static_sem_v12_path or os.environ.get("RETAIM_V12_STATIC_SEM_BIN")
    bus_path_raw = cfg.gts_bus_v12_path or os.environ.get("RETAIM_V12_GTS_BUS_BIN")
    expected_sem_src, expected_sem_sha = _expected_table_identity(
        sem_path_raw,
        fallback_embedded="embedded_v10" if hasattr(native, "static_sem_v10_table") else "embedded_v6",
    )
    expected_bus_src, expected_bus_sha = _expected_table_identity(
        bus_path_raw,
        fallback_embedded=(
            "embedded_v10"
            if hasattr(native, "gts_bus_v10_tables")
            else ("embedded_v9" if hasattr(native, "gts_bus_v9_tables") else "embedded_v7")
        ),
    )

    with safe_open(p, framework="pt", device=str(device)) as f:
        meta = f.metadata() or {}
        if meta.get("arch") != ARCH_V12_NAME:
            raise ValueError(f"v12 checkpoint arch mismatch in {p}: got {meta.get('arch')!r}, expected {ARCH_V12_NAME!r}")
        if meta.get("schema_version") != "12":
            raise ValueError(f"v12 checkpoint schema_version mismatch in {p}: got {meta.get('schema_version')!r}")
        expected_dims = (
            f"{V12_ACTOR_OBS_DIM},{V12_NUM_ENTITY_TOKENS},{V12_TOKEN_FEAT_DIM},"
            f"{ACTION_SPACE_SIZE},{cfg.privileged_dim},{STATIC_SEM_DIM}"
        )
        if meta.get("dims") != expected_dims:
            raise ValueError(
                f"v12 checkpoint dims mismatch in {p}: got {meta.get('dims')!r}, expected {expected_dims!r}"
            )
        for key, expected in (
            ("d_model", str(cfg.d_model)),
            ("n_heads", str(cfg.n_heads)),
            ("n_layers", str(cfg.n_layers)),
            ("use_relu_sq", "true" if cfg.use_relu_sq else "false"),
            ("ffn_mult", str(cfg.ffn_mult)),
            ("actor_h3_blocks", str(cfg.actor_h3_blocks)),
            ("critic_h3_blocks", str(cfg.critic_h3_blocks)),
            ("use_peri_ln", "true" if cfg.use_peri_ln else "false"),
            ("use_full_bus128", "true" if cfg.use_full_bus128 else "false"),
            ("bus_channels", str(cfg.bus_channels)),
            ("privileged_dim", str(cfg.privileged_dim)),
            ("factored_mulligan", "true" if cfg.use_factored_mulligan else "false"),
            ("sem_table_source", expected_sem_src),
            ("bus_table_source", expected_bus_src),
        ):
            if meta.get(key) != expected:
                raise ValueError(f"v12 checkpoint {key} mismatch in {p}: got {meta.get(key)!r}, expected {expected!r}")
        # Float comparison for id_soft_cap_radius
        raw_cap = meta.get("id_soft_cap_radius")
        if raw_cap is None or not math.isclose(float(raw_cap), float(cfg.id_soft_cap_radius), rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                f"v12 checkpoint id_soft_cap_radius mismatch in {p}: got {raw_cap!r}, expected {cfg.id_soft_cap_radius!r}"
            )
        # Sidecar SHA-256 verification (fail closed when checkpoint used sidecars)
        if (expected_sem_src.startswith("sidecar:") or meta.get("sem_table_sha256", "")) and (
            meta.get("sem_table_sha256", "") != expected_sem_sha
        ):
            raise ValueError(
                f"v12 checkpoint sem_table_sha256 mismatch in {p}: "
                f"got {meta.get('sem_table_sha256')!r}, expected {expected_sem_sha!r}"
            )
        if (expected_bus_src.startswith("sidecar:") or meta.get("bus_table_sha256", "")) and (
            meta.get("bus_table_sha256", "") != expected_bus_sha
        ):
            raise ValueError(
                f"v12 checkpoint bus_table_sha256 mismatch in {p}: "
                f"got {meta.get('bus_table_sha256')!r}, expected {expected_bus_sha!r}"
            )
        sd: dict[str, torch.Tensor] = {}
        for k in f.keys():  # noqa: SIM118
            t = f.get_tensor(k)
            sd[k] = t.to(dtype=dtype) if dtype is not None else t
    return sd, meta


__all__ = [
    "ARCH_V12_NAME",
    "SUB_TARGET_SKILL_IDS",
    "SUB_TARGET_SLOTS",
    "V12_ACTOR_OBS_DIM",
    "V12_CONTEXT_TOKENS",
    "V12_CORE_TOKENS",
    "V12_GLOBAL_FEAT_DIM",
    "V12_HISTORY_LEN",
    "V12_HISTORY_TOK_START",
    "V12_MY_DECK_TOK_IDX",
    "V12_MY_PILE_BAG_SLOTS",
    "V12_NUM_ENTITY_TOKENS",
    "V12_OPP_DECK_TOK_IDX",
    "V12_OPP_KNOWN_HAND_LEN",
    "V12_OPP_KNOWN_HAND_TOK_START",
    "V12_OPP_PLAYED_BAG_SLOTS",
    "V12_PRIVILEGED_DIM",
    "V12_RESERVED_TOK_LEN",
    "V12_RESERVED_TOK_START",
    "V12_SAFETENSORS_DIMS_STR",
    "V12_TOKEN_FEAT_DIM",
    "ForwardV12Out",
    "FullBus128Pass",
    "RetaimNetV12",
    "RetaimNetV12Config",
    "build_bus128_prio_feat_v12",
    "export_safetensors_v12",
    "factored_mulligan_logprob_entropy_kl",
    "factored_mulligan_sample",
    "factored_sub_target_logprob_entropy_kl",
    "factored_sub_target_logprobs",
    "load_and_verify_safetensors_v12",
]
