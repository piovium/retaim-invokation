# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tier C `RetaimNet-v7` modular architecture (Steel-Man 1 Unified v7.0 Blueprint).

Additive, strictly non-breaking evolution over `model.py` (`v6.0-final`) where every v7 stack
is independently gated by a boolean toggle in `RetaimNetV7Config`:

1. **Stack A1 — `GTS-Sheaf-Bus` (`use_sheaf_bus`)**:
   Signed cellular-sheaf restriction pass over `char_equip_ids [B, 24]` replacing flat summation,
   plus one Bus Incidence Message Pass over the 32 core tokens backed by GPU-only constant buffers
   `bus_prod [VOCAB_SIZE, 32]` and `bus_cons [VOCAB_SIZE, 32]`.
2. **Stack A2 — `R0-HyperNet` (`use_r0_hypernet`)**:
   2-layer Transformer (`d_m=192, h=4, L=2`) over the 6 characters' static embeddings returning
   `(z_char [B, 6, d], z_matchup [B, d])` with input-only injection into core character tokens
   `[0..6]`, `GLOBAL_CLS_TOK_IDX` (`29`), and `REGISTER_TOK_IDX` (`31`), supporting precomputed
   `matchup_cache` for `0.00 ms` amortized leaf cost.
3. **Stack A3 — `Sheaf-SDPA` (`use_sheaf_sdpa`)**:
   Content-conditioned $SO(2)^{d_h/2}$ Givens rotations applied to `(Q, K, V)` before bias-free
   SDPA (`attn_bias = None`), with exact orthogonal inverse pullback `G_i^T` on attention outputs.
4. **Stack A4 — `2× Mini-Evoformer` (`use_mini_evoformer`)**:
   Compact pair track `Z [B, 32, 32, 32]` with GPU-computed discrete structural + hand-bank edge
   embeddings, 2 outer-product + triangular-multiplicative updates (after trunk layer `1` and
   `L - 2`), bias-free gated Pair→Single readout (`ZERO attn_bias` in SDPA), and pair-aware
   residual to the 5-bank PlayCard pointer.
5. **Stack A5 — `ADT` Guard-Gated Tactical Mode Control (`use_adt_modes`)**:
   `M = 4` stateless mode router `q_t = softmax(W_mode(global_cls))` modulating per-layer FFN
   outputs by `m_l = 1.0 + 0.5 * tanh(q_t @ W_mod_l)` in `[0.5, 1.5]` (BF16-safe).
6. **Stack A6 — Structured Control & Calibration Heads (`use_structured_heads`)**:
   R0-only `belief_static [B, 64]` + prior-canceling Bayes factor `log_bf = belief_pred - belief_static`,
   viability barrier `hji_cbf [B, 8]`, non-negative dice adjoint prices `pmp_lambda [B, 8]`,
   and pre-roll round-boundary value `v_jump [B]`.

When all six v7 toggles are `False`, `RetaimNetV7` is parameter- and output-identical to `v6` `RetaimNet`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file
from torch import nn

from . import _retaim_native as native
from .model import (
    ACTION_SPACE_SIZE,
    ACTIVE_SKILLS_ALL_LEN,
    ACTIVE_SKILLS_TOK_START,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_IN_DIM,
    CHAR_EQUIP_SLOTS,
    CONTEXT_TOKENS,
    CORE_TOKENS,
    EMB_DIM,
    GLOBAL_CLS_TOK_IDX,
    GLOBAL_FEAT_DIM,
    HAND_BANK_FEAT_END,
    HAND_BANK_FEAT_START,
    HEAD_META_DIM,
    HL_NUM_BINS,
    INNATE_SKILLS_LEN,
    MULLIGAN_HAND_LEN,
    MULLIGAN_MASKS_LEN,
    MY_CHARS_LEN,
    MY_CHARS_TOK_START,
    MY_HANDS_LEN,
    MY_HANDS_TOK_START,
    MY_SUMMONS_CTX_START,
    MY_SUMMONS_LEN,
    MY_SUPPORTS_LEN,
    MY_SUPPORTS_TOK_START,
    NUM_ENTITY_TOKENS,
    OPP_CHARS_LEN,
    OPP_CHARS_TOK_START,
    OPP_SUMMONS_LEN,
    OPP_SUMMONS_TOK_START,
    PLAY_TARGETS_PER_CARD,
    PRIVILEGED_DIM,
    PTR_CTX_LEN,
    PTR_DIM,
    REGISTER_TOK_IDX,
    SAFETENSORS_DIMS_STR,
    SELECT_CANDS_CTX_START,
    SELECT_CANDS_LEN,
    STATIC_SEM_DIM,
    TOKEN_FEAT_DIM,
    TOKEN_IN_DIM,
    TOTAL_CHARS_LEN,
    VOCAB_SIZE,
    ResReLuSqBlock,
    _compute_dtype,
    _cross_attention,
    _self_attention,
    layer_schedule,
    rms_norm,
)

ARCH_V7_NAME = "v7.0-sheaf-evoformer-hypernet-adt"
BUS_CHANNELS = 32
R0_D_MODEL = 192
R0_N_HEADS = 4
R0_N_LAYERS = 2
PAIR_DIM = 32
PAIR_EDGE_TYPES = 16
ADT_NUM_MODES = 4
HJI_CBF_DIM = 8
PMP_DICE_LANES = 8
MY_DECK_TOK_IDX = GLOBAL_CLS_TOK_IDX + 1

assert MY_DECK_TOK_IDX == 30
assert REGISTER_TOK_IDX == 31


class MatchupCache(NamedTuple):
    """Cached R0-HyperNet matchup representation (compiled once per match)."""

    z_char: torch.Tensor     # [B, 6, d]
    z_matchup: torch.Tensor  # [B, d]


class ForwardAllV7Out(NamedTuple):
    """Full training output tuple for `RetaimNetV7` (superset of `ForwardAllOut`)."""

    log_probs: torch.Tensor              # [B, 122] FP32
    v_oracle_logits: torch.Tensor        # [B, 31]  FP32
    oracle_win_logit: torch.Tensor       # [B]      FP32
    p_win_logit: torch.Tensor            # [B]      FP32
    belief_pred: torch.Tensor            # [B, 64]  FP32
    aux_eor_hp: torch.Tensor             # [B]      FP32
    aux_eor_ko: torch.Tensor             # [B, 2]   FP32
    aux_char_surv: torch.Tensor          # [B, 6]   FP32
    mode_probs: torch.Tensor | None      # [B, 4]   FP32 (Stack A5, or None if disabled)
    belief_static: torch.Tensor | None   # [B, 64]  FP32 (Stack A6, or None if disabled)
    log_bf: torch.Tensor | None          # [B, 64]  FP32 (Stack A6: belief_pred - belief_static)
    hji_cbf: torch.Tensor | None         # [B, 8]   FP32 (Stack A6, or None if disabled)
    pmp_lambda: torch.Tensor | None      # [B, 8]   FP32 >= 0 (Stack A6, or None if disabled)
    v_jump: torch.Tensor | None          # [B]      FP32 (Stack A6, or None if disabled)


@dataclass(frozen=True)
class RetaimNetV7Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    use_relu_sq: bool = True
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    id_dropout: float = 0.0
    attn_backend: str = "efficient"  # "efficient" | "sdpa" | "flex" | "math"
    # Independent Tier C architecture toggles
    use_sheaf_bus: bool = True
    use_r0_hypernet: bool = True
    use_sheaf_sdpa: bool = True
    use_mini_evoformer: bool = True
    use_adt_modes: bool = True
    use_structured_heads: bool = True
    # Sub-module dimensions
    bus_channels: int = BUS_CHANNELS
    r0_d_model: int = R0_D_MODEL
    r0_n_heads: int = R0_N_HEADS
    r0_n_layers: int = R0_N_LAYERS
    pair_dim: int = PAIR_DIM
    adt_num_modes: int = ADT_NUM_MODES
    use_critic_opp_hand: bool = False  # training-only IAAC; stripped on export (not in metadata_dict)

    @classmethod
    def v6_baseline(cls, **overrides) -> RetaimNetV7Config:
        """All v7 stacks disabled (parameter- and output-identical to `v6` `RetaimNet`)."""
        base = {
            "use_sheaf_bus": False,
            "use_r0_hypernet": False,
            "use_sheaf_sdpa": False,
            "use_mini_evoformer": False,
            "use_adt_modes": False,
            "use_structured_heads": False,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def c1_sheaf_r0(cls, **overrides) -> RetaimNetV7Config:
        """Ablation C1: Stack A1 (`GTS-Sheaf-Bus`) + Stack A2 (`R0-HyperNet`)."""
        base = {
            "use_sheaf_bus": True,
            "use_r0_hypernet": True,
            "use_sheaf_sdpa": False,
            "use_mini_evoformer": False,
            "use_adt_modes": False,
            "use_structured_heads": False,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def c2_sheaf_sdpa(cls, **overrides) -> RetaimNetV7Config:
        """Ablation C2: C1 + Stack A3 (`Sheaf-SDPA`)."""
        base = {
            "use_sheaf_bus": True,
            "use_r0_hypernet": True,
            "use_sheaf_sdpa": True,
            "use_mini_evoformer": False,
            "use_adt_modes": False,
            "use_structured_heads": False,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def c3_evoformer(cls, **overrides) -> RetaimNetV7Config:
        """Ablation C3: C2 + Stack A4 (`2× Mini-Evoformer`)."""
        base = {
            "use_sheaf_bus": True,
            "use_r0_hypernet": True,
            "use_sheaf_sdpa": True,
            "use_mini_evoformer": True,
            "use_adt_modes": False,
            "use_structured_heads": False,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def c4_full(cls, **overrides) -> RetaimNetV7Config:
        """Ablation C4: Full Unified `RetaimNet-v7` (Stacks A1..A6 enabled)."""
        base = {
            "use_sheaf_bus": True,
            "use_r0_hypernet": True,
            "use_sheaf_sdpa": True,
            "use_mini_evoformer": True,
            "use_adt_modes": True,
            "use_structured_heads": True,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def v7_locked(cls, **overrides) -> RetaimNetV7Config:
        """Locked Pareto-optimal `v7.0` architecture (Tier C winner):
        Stacks A1 (`GTS-Sheaf-Bus`) + A2 (`R0-HyperNet`, REGISTER-only) + A5 (`ADT`) + A6 (`Structured Heads`).
        Drops compute-heavy A3 (`Sheaf-SDPA`) and A4 (`Mini-Evoformer`) so all attention stays standard Flash/cuDNN/Metal SDPA.
        """
        base = {
            "use_sheaf_bus": True,
            "use_r0_hypernet": True,
            "use_sheaf_sdpa": False,
            "use_mini_evoformer": False,
            "use_adt_modes": True,
            "use_structured_heads": True,
        }
        base.update(overrides)
        return cls(**base)

    def metadata_dict(self) -> dict[str, str]:
        return {
            "arch": ARCH_V7_NAME,
            "vocab_hash": native.VOCAB_HASH_HEX,
            "dims": SAFETENSORS_DIMS_STR,
            "d_model": str(self.d_model),
            "n_heads": str(self.n_heads),
            "n_layers": str(self.n_layers),
            "use_relu_sq": "true" if self.use_relu_sq else "false",
            "ffn_mult": str(self.ffn_mult),
            "actor_h3_blocks": str(self.actor_h3_blocks),
            "critic_h3_blocks": str(self.critic_h3_blocks),
            "id_dropout": str(self.id_dropout),
            "use_sheaf_bus": "true" if self.use_sheaf_bus else "false",
            "use_r0_hypernet": "true" if self.use_r0_hypernet else "false",
            "use_sheaf_sdpa": "true" if self.use_sheaf_sdpa else "false",
            "use_mini_evoformer": "true" if self.use_mini_evoformer else "false",
            "use_adt_modes": "true" if self.use_adt_modes else "false",
            "use_structured_heads": "true" if self.use_structured_heads else "false",
            "bus_channels": str(self.bus_channels),
            "r0_d_model": str(self.r0_d_model),
            "r0_n_heads": str(self.r0_n_heads),
            "r0_n_layers": str(self.r0_n_layers),
            "pair_dim": str(self.pair_dim),
            "adt_num_modes": str(self.adt_num_modes),
            "weight_layout": "pytorch",
        }


# ---------------------------------------------------------------------------
# Pure mathematical helpers (Givens SO(2), HJI-CBF expectile, ADT entropy/JS)
# ---------------------------------------------------------------------------


def compute_givens_cs(
    cos_sin_raw: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize raw `(cos_raw, sin_raw)` pairs `[..., 2]` onto the unit circle $SO(2)$.

    Normalizes in FP32 with `rsqrt(cos^2 + sin^2 + eps)` for exact norm preservation and
    BF16 safety, then returns `(c, s)` in `cos_sin_raw.dtype`.
    """
    raw_f32 = cos_sin_raw.float()
    cos_raw = raw_f32[..., 0]
    sin_raw = raw_f32[..., 1]
    inv_norm = torch.rsqrt(cos_raw * cos_raw + sin_raw * sin_raw + eps)
    c = (cos_raw * inv_norm).to(cos_sin_raw.dtype)
    s = (sin_raw * inv_norm).to(cos_sin_raw.dtype)
    return c, s


def apply_givens(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal $SO(2)^{d_h/2}$ Givens rotation $G x$ to even/odd pairs of `x`."""
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = c * x0 - s * x1
    y1 = s * x0 + c * x1
    return torch.stack((y0, y1), dim=-1).flatten(-2)


def apply_givens_transpose(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Apply exact orthogonal inverse pullback $G^T x$ to even/odd pairs of `x`."""
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = c * x0 + s * x1
    y1 = -s * x0 + c * x1
    return torch.stack((y0, y1), dim=-1).flatten(-2)


def expectile_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """Asymmetric expectile loss $L_\\tau(u) = |\\tau - \\mathbf{1}(u < 0)| u^2$ for HJI-CBF viability.

    For `tau = 0.15`, optimistic over-predictions (`target < pred`) receive weight `0.85` while
    conservative under-predictions receive weight `0.15`.
    """
    if not (0.0 < tau < 1.0):
        raise ValueError(f"expectile tau must be in (0, 1), got {tau}")
    diff = target.float() - pred.float()
    weight = torch.where(diff < 0.0, 1.0 - tau, tau)
    return (weight * diff.square()).mean()


def adt_mode_entropy(
    mode_probs: torch.Tensor,
    eps: float = 1e-8,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute batch-marginal mode entropy $H(\\bar{q})$ for ADT collapse monitoring."""
    mp = mode_probs.float()
    if mask is not None:
        w = (mask.float() > 0.5).float()
        denom = w.sum()
        q_bar = ((mp * w.unsqueeze(-1)).sum(dim=0) / denom.clamp_min(1.0)).clamp_min(eps)
        ent = -(q_bar * torch.log(q_bar)).sum()
        return torch.where(denom > 0.0, ent, mp.sum() * 0.0)
    else:
        q_bar = mp.mean(dim=0).clamp_min(eps)
    return -(q_bar * torch.log(q_bar)).sum()


def adt_dwell_js_loss(
    mode_probs_t: torch.Tensor,
    mode_probs_next: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Symmetric Jensen-Shannon divergence between consecutive step mode distributions."""
    p = mode_probs_t.float().clamp_min(eps)
    q = mode_probs_next.float().clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p) - torch.log(m))).sum(dim=-1)
    kl_qm = (q * (torch.log(q) - torch.log(m))).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm)).mean()


def _build_default_bus_tables(
    static_sem: torch.Tensor,
    bus_channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic low-rank projection of `STATIC_SEM` into default `(bus_prod, bus_cons)`.

    Row 0 (padding ID) is strictly zeroed. Replaced when AOT `.gts` `PROD_BUS`/`CONS_BUS`
    tables are loaded via `RetaimNetV7.load_bus_incidence`.
    """
    g = torch.Generator().manual_seed(0x5EAF_B051)
    w_prod = torch.randn((STATIC_SEM_DIM, bus_channels), generator=g, dtype=torch.float32)
    w_cons = torch.randn((STATIC_SEM_DIM, bus_channels), generator=g, dtype=torch.float32)
    # QR orthogonalization keeps the 32 default bus lanes well-conditioned.
    q_prod, _ = torch.linalg.qr(w_prod)
    q_cons, _ = torch.linalg.qr(w_cons)
    bus_prod = F.normalize(static_sem.float() @ q_prod, p=2, dim=-1, eps=1e-6)
    bus_cons = F.normalize(static_sem.float() @ q_cons, p=2, dim=-1, eps=1e-6)
    bus_prod[0].zero_()
    bus_cons[0].zero_()
    return bus_prod.contiguous(), bus_cons.contiguous()


def _build_core_pair_edge_ids() -> torch.Tensor:
    """Build `[32, 32]` discrete structural pair-edge ID matrix for Mini-Evoformer `E_core`."""
    edges = torch.zeros((CORE_TOKENS, CORE_TOKENS), dtype=torch.long)

    def _side(idx: int) -> int:
        if idx < OPP_CHARS_TOK_START:
            return 1  # my_chars
        if idx < MY_HANDS_TOK_START:
            return 2  # opp_chars
        if idx < OPP_SUMMONS_TOK_START:
            return 1  # my_hands, active_skills, my_supports
        if idx < GLOBAL_CLS_TOK_IDX:
            return 2  # opp_summons
        if idx == MY_DECK_TOK_IDX:
            return 1
        return 0  # global_cls (29), register (31)

    for i in range(CORE_TOKENS):
        si = _side(i)
        for j in range(CORE_TOKENS):
            sj = _side(j)
            if i == j:
                edges[i, j] = 1
            elif (i < OPP_CHARS_TOK_START and j < OPP_CHARS_TOK_START) or (
                OPP_CHARS_TOK_START <= i < MY_HANDS_TOK_START
                and OPP_CHARS_TOK_START <= j < MY_HANDS_TOK_START
            ):
                edges[i, j] = 2 if (j - i) % 3 == 1 else 3
            elif (i < OPP_CHARS_TOK_START <= j < MY_HANDS_TOK_START) or (
                j < OPP_CHARS_TOK_START <= i < MY_HANDS_TOK_START
            ):
                edges[i, j] = 4
            elif MY_HANDS_TOK_START <= i < ACTIVE_SKILLS_TOK_START and j < OPP_CHARS_TOK_START:
                edges[i, j] = 7
            elif MY_HANDS_TOK_START <= i < ACTIVE_SKILLS_TOK_START and OPP_CHARS_TOK_START <= j < MY_HANDS_TOK_START:
                edges[i, j] = 8
            elif (
                MY_HANDS_TOK_START <= i < ACTIVE_SKILLS_TOK_START
                and MY_SUPPORTS_TOK_START <= j < OPP_SUMMONS_TOK_START
            ):
                edges[i, j] = 9
            elif (
                MY_HANDS_TOK_START <= i < ACTIVE_SKILLS_TOK_START
                and OPP_SUMMONS_TOK_START <= j < GLOBAL_CLS_TOK_IDX
            ):
                edges[i, j] = 10
            elif ACTIVE_SKILLS_TOK_START <= i < MY_SUPPORTS_TOK_START and j < MY_HANDS_TOK_START:
                edges[i, j] = 11
            elif i in (GLOBAL_CLS_TOK_IDX, REGISTER_TOK_IDX) or j in (GLOBAL_CLS_TOK_IDX, REGISTER_TOK_IDX):
                edges[i, j] = 12
            elif si != 0 and si == sj:
                edges[i, j] = 5
            elif si != 0 and sj != 0 and si != sj:
                edges[i, j] = 6
            else:
                edges[i, j] = 0
    return edges


def _build_hand_bank_core_mask() -> torch.Tensor:
    """Build `[5, 32]` mapping from the 5 hand target banks to Core 32 token columns."""
    mask = torch.zeros((5, CORE_TOKENS), dtype=torch.float32)
    mask[0, MY_CHARS_TOK_START : MY_CHARS_TOK_START + MY_CHARS_LEN] = 1.0
    mask[1, OPP_CHARS_TOK_START : OPP_CHARS_TOK_START + OPP_CHARS_LEN] = 1.0
    mask[2, MY_SUPPORTS_TOK_START : MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN] = 1.0
    # Bank 3 (`my_summons`) lives in Context 64, so row 3 remains 0 in Core 32.
    mask[4, OPP_SUMMONS_TOK_START : OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN] = 1.0
    return mask


def evoformer_schedule(n_layers: int) -> dict[int, list[int]]:
    """Return mapping `trunk_layer_idx -> list[evo_block_idx]` for the 2× Mini-Evoformer track.

    For `n_layers >= 4` (including `L=6`), runs after layer `1` and layer `n_layers - 2`.
    """
    if n_layers >= 4:
        return {1: [0], n_layers - 2: [1]}
    if n_layers >= 2:
        return {0: [0], n_layers - 1: [1]}
    return {0: [0, 1]}


# ---------------------------------------------------------------------------
# Stack A1: GTS-Sheaf-Bus modules
# ---------------------------------------------------------------------------


class SheafEquipRestriction(nn.Module):
    """Signed cellular-sheaf restriction pass over 6 characters × 4 equipment/status slots."""

    def __init__(self, d_model: int, equip_in_dim: int = CHAR_EQUIP_IN_DIM) -> None:
        super().__init__()
        self.w_r = nn.Linear(d_model + equip_in_dim, d_model, bias=False)
        self.w_v = nn.Linear(equip_in_dim, d_model, bias=False)

    def forward(
        self,
        h_chars: torch.Tensor,     # [B, 6, d]
        eq_in: torch.Tensor,       # [B, 6, 4, 96]
        eq_present: torch.Tensor,  # [B, 6, 4, 1]
    ) -> torch.Tensor:
        h_c_exp = h_chars.unsqueeze(2).expand(-1, -1, eq_in.shape[2], -1)
        r_ce = torch.tanh(self.w_r(torch.cat((h_c_exp, eq_in), dim=-1)))
        v_ce = self.w_v(eq_in)
        delta_c = ((r_ce * v_ce) * eq_present).sum(dim=2)
        return h_chars + delta_c


class BusIncidencePass(nn.Module):
    """Single-hop hypergraph incidence message pass over Core 32 via `(bus_prod, bus_cons)`."""

    def __init__(self, d_model: int, bus_channels: int = BUS_CHANNELS) -> None:
        super().__init__()
        d_bus = max(16, d_model // 2)
        self.bus_in = nn.Linear(d_model, d_bus, bias=False)
        self.bus_out = nn.Linear(d_bus, d_model, bias=False)
        self.bus_gate = nn.Linear(d_model, bus_channels, bias=True)
        self.inv_scale = 1.0 / math.sqrt(CORE_TOKENS)

    def forward(
        self,
        core: torch.Tensor,            # [B, 32, d]
        core_vocab_ids: torch.Tensor,  # [B, 32]
        core_present: torch.Tensor,    # [B, 32, 1]
        bus_prod_table: torch.Tensor,  # [VOCAB_SIZE, K]
        bus_cons_table: torch.Tensor,  # [VOCAB_SIZE, K]
    ) -> torch.Tensor:
        dtype = core.dtype
        ids = core_vocab_ids.clamp(0, bus_prod_table.shape[0] - 1)
        p_mat = F.embedding(ids, bus_prod_table).to(dtype) * core_present  # [B, 32, K]
        c_mat = F.embedding(ids, bus_cons_table).to(dtype) * core_present  # [B, 32, K]
        h = rms_norm(core)
        v_prod = self.bus_in(h)  # [B, 32, d_bus]
        bus_state = torch.bmm(p_mat.transpose(1, 2), v_prod) * self.inv_scale  # [B, K, d_bus]
        gate = torch.sigmoid(self.bus_gate(h))  # [B, 32, K]
        bus_read = torch.bmm(c_mat * gate, bus_state)  # [B, 32, d_bus]
        return core + self.bus_out(bus_read)


# ---------------------------------------------------------------------------
# Stack A2: R0-HyperNet modules
# ---------------------------------------------------------------------------


class _R0TransformerBlock(nn.Module):
    def __init__(self, d_m: int, n_heads: int, use_relu_sq: bool, attn_backend: str) -> None:
        super().__init__()
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, d_m // self.n_heads)
        self.use_relu_sq = use_relu_sq
        self.attn_backend = attn_backend
        self.qkv = nn.Linear(d_m, d_m * 3, bias=False)
        self.self_gate = nn.Linear(d_m, self.n_heads, bias=False)
        self.o_proj = nn.Linear(d_m, d_m, bias=False)
        d_ff = d_m * 2
        if use_relu_sq:
            self.relu_fc1: nn.Linear | None = nn.Linear(d_m, d_ff, bias=False)
            self.relu_fc2: nn.Linear | None = nn.Linear(d_ff, d_m, bias=False)
            self.gate_up: nn.Linear | None = None
            self.down: nn.Linear | None = None
        else:
            self.relu_fc1 = None
            self.relu_fc2 = None
            self.gate_up = nn.Linear(d_m, d_ff * 2, bias=False)
            self.down = nn.Linear(d_ff, d_m, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, d = x.shape
        h_s = rms_norm(x)
        q_raw, k_raw, v_raw = self.qkv(h_s).chunk(3, dim=-1)
        q = rms_norm(q_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
        k = rms_norm(k_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v_raw.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        # 100% bias-free SDPA
        attn_out = _self_attention(q, k, v, self.attn_backend).transpose(1, 2)
        gate = torch.sigmoid(self.self_gate(h_s)).unsqueeze(-1)
        x = x + self.o_proj((attn_out * gate).reshape(bsz, seq, d))

        h_f = rms_norm(x)
        if self.use_relu_sq:
            assert self.relu_fc1 is not None and self.relu_fc2 is not None
            r = F.relu(self.relu_fc1(h_f))
            ff = self.relu_fc2(r * r)
        else:
            assert self.gate_up is not None and self.down is not None
            g, u = self.gate_up(h_f).chunk(2, dim=-1)
            ff = self.down(F.silu(g) * u)
        return x + ff


class R0HyperNet(nn.Module):
    """2-layer Matchup Compiler (`d_m=192, h=4, L=2`) over the 6 characters' static embeddings."""

    def __init__(
        self,
        d_out: int,
        d_m: int = R0_D_MODEL,
        n_heads: int = R0_N_HEADS,
        n_layers: int = R0_N_LAYERS,
        use_relu_sq: bool = True,
        attn_backend: str = "efficient",
    ) -> None:
        super().__init__()
        self.id_proj = nn.Linear(EMB_DIM, d_m, bias=False)
        self.sem_proj = nn.Linear(STATIC_SEM_DIM, d_m, bias=False)
        self.char_pos_emb = nn.Embedding(TOTAL_CHARS_LEN, d_m)
        self.blocks = nn.ModuleList(
            [_R0TransformerBlock(d_m, n_heads, use_relu_sq, attn_backend) for _ in range(n_layers)]
        )
        self.out_char_proj = nn.Linear(d_m, d_out, bias=False)
        self.out_matchup_proj = nn.Linear(d_m * 2, d_out, bias=True)
        nn.init.normal_(self.char_pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_char_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_matchup_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_matchup_proj.bias)

    def forward(self, id_vec: torch.Tensor, sem_vec: torch.Tensor) -> MatchupCache:
        h = F.silu(rms_norm(self.id_proj(id_vec) + self.sem_proj(sem_vec)))
        h = h + self.char_pos_emb.weight.to(h.dtype).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        h_norm = rms_norm(h)
        z_char = self.out_char_proj(h_norm)  # [B, 6, d_out]
        my_mean = h_norm[:, :MY_CHARS_LEN, :].mean(dim=1)
        opp_mean = h_norm[:, MY_CHARS_LEN:TOTAL_CHARS_LEN, :].mean(dim=1)
        z_matchup = self.out_matchup_proj(torch.cat((my_mean, opp_mean), dim=-1))  # [B, d_out]
        return MatchupCache(z_char=z_char, z_matchup=z_matchup)


# ---------------------------------------------------------------------------
# Stack A4: Mini-Evoformer Compact Pair Track
# ---------------------------------------------------------------------------


class MiniEvoformerBlock(nn.Module):
    """Compact Pair-track update: Outer-Product Mean + Triangular Multiplicative + Bias-Free Readout."""

    def __init__(self, d_model: int, d_pair: int = PAIR_DIM) -> None:
        super().__init__()
        self.inv_scale = 1.0 / math.sqrt(CORE_TOKENS)
        # Single -> Pair outer-product bilinear update
        self.opm_left = nn.Linear(d_model, d_pair, bias=False)
        self.opm_right = nn.Linear(d_model, d_pair, bias=False)
        self.opm_out = nn.Linear(d_pair, d_pair, bias=False)
        # Triangular multiplicative update (`silu(a) * silu(b)` via 1 einsum)
        self.tri_ab = nn.Linear(d_pair, d_pair * 2, bias=False)
        self.tri_gate = nn.Linear(d_pair, d_pair, bias=False)
        self.tri_out = nn.Linear(d_pair, d_pair, bias=False)
        # Compact ReLU^2 pair transition
        self.pair_fc1 = nn.Linear(d_pair, d_pair * 2, bias=False)
        self.pair_fc2 = nn.Linear(d_pair * 2, d_pair, bias=False)
        # Bias-free gated Pair -> Single readout (`ZERO attn_bias` in SDPA)
        self.read_gate = nn.Linear(d_model, d_pair, bias=False)
        self.read_proj = nn.Linear(d_pair, d_model, bias=False)

    def forward(self, core: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Outer-product bilinear update from core
        h = rms_norm(core)
        a = self.opm_left(h)   # [B, 32, d_pair]
        b = self.opm_right(h)  # [B, 32, d_pair]
        z = z + self.opm_out(a.unsqueeze(2) * b.unsqueeze(1))

        # 2. Triangular multiplicative update via 1 einsum
        z_n = rms_norm(z)
        ta, tb = self.tri_ab(z_n).chunk(2, dim=-1)
        tri = torch.einsum("bikc,bjkc->bijc", F.silu(ta), F.silu(tb)) * self.inv_scale
        tri_g = torch.sigmoid(self.tri_gate(z_n))
        z = z + tri_g * self.tri_out(rms_norm(tri))

        # 3. Pair ReLU^2 transition
        r = F.relu(self.pair_fc1(rms_norm(z)))
        z = z + self.pair_fc2(r * r)

        # 4. Bias-free gated Pair -> Single readout (`core <- core + proj(gate(core) * mean_j(Z_ij))`)
        z_mean = rms_norm(z.mean(dim=2))  # [B, 32, d_pair]
        r_gate = torch.sigmoid(self.read_gate(h))  # [B, 32, d_pair]
        core = core + self.read_proj(r_gate * z_mean)
        return core, z


# ---------------------------------------------------------------------------
# HybridBlockV7 (supports Sheaf-SDPA + ADT FFN modulation, 100% bias-free SDPA)
# ---------------------------------------------------------------------------


class HybridBlockV7(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        use_relu_sq: bool,
        ffn_mult: int,
        has_cross: bool,
        has_self: bool,
        attn_backend: str,
        use_sheaf_sdpa: bool,
    ) -> None:
        super().__init__()
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, d // self.n_heads)
        if use_sheaf_sdpa and has_self and (self.head_dim % 2 != 0):
            raise ValueError(f"Sheaf-SDPA requires even head_dim, got {self.head_dim} (d={d}, h={n_heads})")
        self.use_relu_sq = use_relu_sq
        self.has_cross = has_cross
        self.has_self = has_self
        self.attn_backend = attn_backend
        self.use_sheaf_sdpa = use_sheaf_sdpa and has_self
        d_ff = d * ffn_mult if use_relu_sq else d * 2

        if has_cross:
            self.cross_q: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cross_gate: nn.Linear | None = nn.Linear(d, self.n_heads, bias=False)
            self.cross_o: nn.Linear | None = nn.Linear(d, d, bias=False)
        else:
            self.cross_q = None
            self.cross_gate = None
            self.cross_o = None

        if has_self:
            self.qkv: nn.Linear | None = nn.Linear(d, d * 3, bias=False)
            self.self_gate: nn.Linear | None = nn.Linear(d, self.n_heads, bias=False)
            self.o_proj: nn.Linear | None = nn.Linear(d, d, bias=False)
        else:
            self.qkv = None
            self.self_gate = None
            self.o_proj = None

        if self.use_sheaf_sdpa:
            # Predicts (cos_raw, sin_raw) per token & head-pair: h * (head_dim // 2) * 2 = d
            self.sheaf_rot: nn.Linear | None = nn.Linear(d, self.n_heads * self.head_dim, bias=True)
            nn.init.normal_(self.sheaf_rot.weight, mean=0.0, std=0.01)
            with torch.no_grad():
                # Start near identity rotation G_i = I (cos=1, sin=0)
                self.sheaf_rot.bias.zero_()
                self.sheaf_rot.bias[0::2].fill_(1.0)
        else:
            self.sheaf_rot = None

        if use_relu_sq:
            self.gate_up: nn.Linear | None = None
            self.down: nn.Linear | None = None
            self.relu_fc1: nn.Linear | None = nn.Linear(d, d_ff, bias=False)
            self.relu_fc2: nn.Linear | None = nn.Linear(d_ff, d, bias=False)
        else:
            self.gate_up = nn.Linear(d, d_ff * 2, bias=False)
            self.down = nn.Linear(d_ff, d, bias=False)
            self.relu_fc1 = None
            self.relu_fc2 = None

    def forward(
        self,
        x: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        ctx_bias: torch.Tensor,
        return_kv: bool = False,
        ffn_mod: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq, d = x.shape

        # 1. Core -> Context Cross-Attention (32 x 64, shared K/V, padding mask only, attn_bias=None)
        if self.cross_q is not None and self.cross_gate is not None and self.cross_o is not None:
            h_c = rms_norm(x)
            q_c = rms_norm(self.cross_q(h_c).view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            cross_out = _cross_attention(q_c, k_ctx, v_ctx, ctx_bias, self.attn_backend).transpose(1, 2)
            c_gate = torch.sigmoid(self.cross_gate(h_c)).unsqueeze(-1)
            x = x + self.cross_o((cross_out * c_gate).reshape(bsz, seq, d))

        # 2. Core Self-Attention (32 x 32, pre-swap QK-Norm, optional SO(2) Sheaf-SDPA, attn_bias=None)
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.qkv is not None and self.self_gate is not None and self.o_proj is not None:
            h_s = rms_norm(x)
            q_raw, k_raw, v_raw = self.qkv(h_s).chunk(3, dim=-1)
            q = rms_norm(q_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            k = rms_norm(k_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            v = v_raw.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            if return_kv:
                kv_out = (k, v)
            if self.sheaf_rot is not None:
                rot_raw = self.sheaf_rot(h_s).view(bsz, seq, self.n_heads, self.head_dim // 2, 2).transpose(1, 2)
                c_rot, s_rot = compute_givens_cs(rot_raw)
                q_sdpa = apply_givens(q, c_rot, s_rot)
                k_sdpa = apply_givens(k, c_rot, s_rot)
                v_sdpa = apply_givens(v, c_rot, s_rot)
                attn_rot = _self_attention(q_sdpa, k_sdpa, v_sdpa, self.attn_backend)
                self_out = apply_givens_transpose(attn_rot, c_rot, s_rot).transpose(1, 2)
            else:
                self_out = _self_attention(q, k, v, self.attn_backend).transpose(1, 2)
            s_gate = torch.sigmoid(self.self_gate(h_s)).unsqueeze(-1)
            x = x + self.o_proj((self_out * s_gate).reshape(bsz, seq, d))

        # 3. FFN (Core 32 tokens only, optional ADT bounded [0.5, 1.5] modulation)
        h_f = rms_norm(x)
        if self.use_relu_sq:
            assert self.relu_fc1 is not None and self.relu_fc2 is not None
            r = F.relu(self.relu_fc1(h_f))
            ff = self.relu_fc2(r * r)
        else:
            assert self.gate_up is not None and self.down is not None
            gate, up = self.gate_up(h_f).chunk(2, dim=-1)
            ff = self.down(F.silu(gate) * up)
        if ffn_mod is not None:
            ff = ff * ffn_mod.unsqueeze(1)
        return x + ff, kv_out


# ---------------------------------------------------------------------------
# RetaimNetV7
# ---------------------------------------------------------------------------


class RetaimNetV7(nn.Module):
    def __init__(self, cfg: RetaimNetV7Config) -> None:
        super().__init__()
        if cfg.n_layers < 1:
            raise ValueError(f"RetaimNetV7 requires n_layers >= 1, got {cfg.n_layers}")
        if cfg.ffn_mult < 1:
            raise ValueError(f"RetaimNetV7 requires ffn_mult >= 1, got {cfg.ffn_mult}")
        if cfg.actor_h3_blocks < 0:
            raise ValueError(f"RetaimNetV7 requires actor_h3_blocks >= 0, got {cfg.actor_h3_blocks}")
        if cfg.critic_h3_blocks < 0:
            raise ValueError(f"RetaimNetV7 requires critic_h3_blocks >= 0, got {cfg.critic_h3_blocks}")
        if not (0.0 <= cfg.id_dropout < 1.0):
            raise ValueError(f"RetaimNetV7 requires id_dropout in [0.0, 1.0), got {cfg.id_dropout}")
        if cfg.d_model % max(1, cfg.n_heads) != 0:
            raise ValueError(f"d_model={cfg.d_model} must be divisible by n_heads={cfg.n_heads}")

        self.cfg = cfg
        d = cfg.d_model
        n_heads = max(1, cfg.n_heads)
        d_pwin = max(1, d // 2)
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ptr_scale = 1.0 / math.sqrt(PTR_DIM)

        # Non-Param constant buffers loaded straight from `retaim-core` / `retaim-env`
        dense_lut = torch.tensor(native.dense_to_vocab_lut(), dtype=torch.long)
        static_sem = torch.tensor(native.static_sem_table(), dtype=torch.float32).view(
            VOCAB_SIZE, STATIC_SEM_DIM
        )
        hl_centers = torch.tensor(native.hl_bin_centers(), dtype=torch.float32)
        mull_bits = torch.zeros((MULLIGAN_HAND_LEN, MULLIGAN_MASKS_LEN), dtype=torch.float32)
        for i in range(MULLIGAN_HAND_LEN):
            for m in range(MULLIGAN_MASKS_LEN):
                if ((m >> i) & 1) != 0:
                    mull_bits[i, m] = 1.0
        self.register_buffer("dense_to_vocab", dense_lut, persistent=False)
        self.register_buffer("static_sem", static_sem, persistent=False)
        self.register_buffer("hl_bin_centers", hl_centers, persistent=False)
        self.register_buffer("mulligan_bits", mull_bits, persistent=False)

        # Stack A1 constant GPU-only Bus Incidence buffers (`persistent=False`), SSOT from `retaim-core`
        if cfg.use_sheaf_bus:
            if cfg.bus_channels == BUS_CHANNELS and hasattr(native, "gts_bus_tables"):
                raw_prod, raw_cons = native.gts_bus_tables()
                bus_prod = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
                bus_cons = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            else:
                bus_prod, bus_cons = _build_default_bus_tables(static_sem, cfg.bus_channels)
            self.register_buffer("bus_prod", bus_prod, persistent=False)
            self.register_buffer("bus_cons", bus_cons, persistent=False)

        # Stack A4 constant GPU-only structural pair edge + hand-bank masks (`persistent=False`)
        if cfg.use_mini_evoformer:
            self.register_buffer("core_pair_edge_ids", _build_core_pair_edge_ids(), persistent=False)
            self.register_buffer("hand_bank_core_mask", _build_hand_bank_core_mask(), persistent=False)

        # Shared v6-compatible input embeddings
        self.id_emb = nn.Embedding(cfg.vocab_size, EMB_DIM)
        self.equip_slot_emb = nn.Embedding(4, EMB_DIM)

        # Stack A1: GTS-Sheaf-Bus vs flat v6 `char_equip_fc`
        if cfg.use_sheaf_bus:
            self.char_equip_fc: nn.Linear | None = None
            self.sheaf_equip: SheafEquipRestriction | None = SheafEquipRestriction(d, CHAR_EQUIP_IN_DIM)
            self.sheaf_bus: BusIncidencePass | None = BusIncidencePass(d, cfg.bus_channels)
        else:
            self.char_equip_fc = nn.Linear(CHAR_EQUIP_IN_DIM, d, bias=False)
            self.sheaf_equip = None
            self.sheaf_bus = None

        # Stack A2: R0-HyperNet
        if cfg.use_r0_hypernet:
            self.r0_hypernet: R0HyperNet | None = R0HyperNet(
                d_out=d,
                d_m=cfg.r0_d_model,
                n_heads=cfg.r0_n_heads,
                n_layers=cfg.r0_n_layers,
                use_relu_sq=cfg.use_relu_sq,
                attn_backend=cfg.attn_backend,
            )
        else:
            self.r0_hypernet = None

        self.global_fc = nn.Linear(GLOBAL_FEAT_DIM, d, bias=True)
        self.token_fc = nn.Linear(TOKEN_IN_DIM, d, bias=False)

        self.core_pos_emb = nn.Embedding(CORE_TOKENS, d)
        self.ctx_pos_emb = nn.Embedding(CONTEXT_TOKENS, d)

        self.cross_kv = nn.Linear(d, d * 2, bias=False)

        # Stack A4: 2× Mini-Evoformer Compact Pair Track
        if cfg.use_mini_evoformer:
            self.pair_left: nn.Linear | None = nn.Linear(d, cfg.pair_dim, bias=False)
            self.pair_right: nn.Linear | None = nn.Linear(d, cfg.pair_dim, bias=False)
            self.pair_edge_emb: nn.Embedding | None = nn.Embedding(PAIR_EDGE_TYPES, cfg.pair_dim)
            self.pair_hand_aff_proj: nn.Linear | None = nn.Linear(2, cfg.pair_dim, bias=False)
            self.evo_blocks: nn.ModuleList | None = nn.ModuleList(
                [MiniEvoformerBlock(d, cfg.pair_dim) for _ in range(2)]
            )
            self.pair_play_head: nn.Linear | None = nn.Linear(cfg.pair_dim, 1, bias=False)
            nn.init.normal_(self.pair_edge_emb.weight, mean=0.0, std=0.02)
            self._evo_schedule = evoformer_schedule(cfg.n_layers)
        else:
            self.pair_left = None
            self.pair_right = None
            self.pair_edge_emb = None
            self.pair_hand_aff_proj = None
            self.evo_blocks = None
            self.pair_play_head = None
            self._evo_schedule = {}

        # Stack A5: ADT Guard-Gated Tactical Mode Control
        if cfg.use_adt_modes:
            self.adt_mode_router: nn.Linear | None = nn.Linear(d, cfg.adt_num_modes, bias=True)
            self.adt_mod: nn.ModuleList | None = nn.ModuleList(
                [nn.Linear(cfg.adt_num_modes, d, bias=False) for _ in range(cfg.n_layers)]
            )
            for mod_lin in self.adt_mod:
                nn.init.normal_(mod_lin.weight, mean=0.0, std=0.02)
        else:
            self.adt_mode_router = None
            self.adt_mod = None

        # Core Transformer Trunk (Alt-A1-Fixed + optional Sheaf-SDPA + optional ADT modulation)
        self.blocks = nn.ModuleList(
            [
                HybridBlockV7(
                    d=d,
                    n_heads=n_heads,
                    use_relu_sq=cfg.use_relu_sq,
                    ffn_mult=cfg.ffn_mult,
                    has_cross=layer_schedule(i, cfg.n_layers)[0],
                    has_self=layer_schedule(i, cfg.n_layers)[1],
                    attn_backend=cfg.attn_backend,
                    use_sheaf_sdpa=cfg.use_sheaf_sdpa,
                )
                for i in range(cfg.n_layers)
            ]
        )

        # Reused-KV [9]x32 pointer cross-attention updating select_cands[0..5] & my_summons[5..9]
        self.ptr_ctx_q = nn.Linear(d, d, bias=False)
        self.ptr_ctx_gate = nn.Linear(d, n_heads, bias=False)
        self.ptr_ctx_o = nn.Linear(d, d, bias=False)

        self.ctx_fc = nn.Linear(d * 3, d, bias=True)

        # Configurable H3 post-pooling residual trunks
        self.actor_h3 = nn.ModuleList([ResReLuSqBlock(d, d * 2) for _ in range(cfg.actor_h3_blocks)])
        self.critic_h3 = nn.ModuleList([ResReLuSqBlock(d, d * 2) for _ in range(cfg.critic_h3_blocks)])

        self.ptr_switch = nn.Linear(d, 1, bias=False)
        self.ptr_skill = nn.Linear(d, 1, bias=False)
        self.ptr_card_q = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_hand_scalars = nn.Linear(d, 2, bias=False)
        self.ptr_my_char_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_opp_char_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_my_supp_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_my_summ_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_opp_summ_k = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_mulligan = nn.Linear(d, 1, bias=False)
        self.ptr_select_q = nn.Linear(d, PTR_DIM, bias=False)
        self.ptr_select_k = nn.Linear(d, PTR_DIM, bias=False)
        self.head_meta = nn.Linear(d, HEAD_META_DIM, bias=True)

        self.critic_fc1 = nn.Linear(d + PRIVILEGED_DIM, d, bias=True)
        self.critic_hl = nn.Linear(d, HL_NUM_BINS, bias=True)
        self.critic_win = nn.Linear(d, 1, bias=True)
        if cfg.use_critic_opp_hand:
            self.critic_opp_hand_fc: nn.Linear | None = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=True)
            self.critic_opp_hand_proj: nn.Linear | None = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.critic_opp_hand_proj.weight)
            nn.init.zeros_(self.critic_opp_hand_proj.bias)
        else:
            self.critic_opp_hand_fc = None
            self.critic_opp_hand_proj = None

        self.pwin_fc1 = nn.Linear(d, d_pwin, bias=True)
        self.pwin_fc2 = nn.Linear(d_pwin, 1, bias=True)

        self.belief_fc1 = nn.Linear(d, d, bias=True)
        self.belief_fc2 = nn.Linear(d, PRIVILEGED_DIM, bias=True)

        self.aux_eor_hp = nn.Linear(d, 1, bias=True)
        self.aux_eor_ko = nn.Linear(d, 2, bias=True)
        self.aux_char_surv = nn.Linear(d, 1, bias=True)

        # Stack A6: Structured Control & Calibration Heads
        if cfg.use_structured_heads:
            static_in_dim = d if cfg.use_r0_hypernet else (EMB_DIM + STATIC_SEM_DIM) * 2
            static_hid = 64
            self.belief_static_fc1: nn.Linear | None = nn.Linear(static_in_dim, static_hid, bias=True)
            self.belief_static_fc2: nn.Linear | None = nn.Linear(static_hid, PRIVILEGED_DIM, bias=True)
            self.hji_cbf_head: nn.Linear | None = nn.Linear(d, HJI_CBF_DIM, bias=True)
            self.pmp_lambda_head: nn.Linear | None = nn.Linear(d, PMP_DICE_LANES, bias=True)
            self.v_jump_head: nn.Linear | None = nn.Linear(d, 1, bias=True)
        else:
            self.belief_static_fc1 = None
            self.belief_static_fc2 = None
            self.hji_cbf_head = None
            self.pmp_lambda_head = None
            self.v_jump_head = None

        # Clean v6.0-final embedding initialization (padding row 0 zeroed).
        nn.init.normal_(self.id_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()
        nn.init.normal_(self.core_pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.ctx_pos_emb.weight, mean=0.0, std=0.02)

    def load_bus_incidence(self, bus_prod: torch.Tensor, bus_cons: torch.Tensor) -> None:
        """Replace GPU-only `(bus_prod, bus_cons)` constant tables with AOT `.gts` incidence matrices."""
        if not self.cfg.use_sheaf_bus:
            raise RuntimeError("Cannot load bus incidence tables when use_sheaf_bus=False")
        expected = (VOCAB_SIZE, self.cfg.bus_channels)
        if tuple(bus_prod.shape) != expected or tuple(bus_cons.shape) != expected:
            raise ValueError(
                f"Expected bus_prod/bus_cons shape {expected}, got {tuple(bus_prod.shape)} / {tuple(bus_cons.shape)}"
            )
        self.bus_prod.copy_(bus_prod.to(device=self.bus_prod.device, dtype=self.bus_prod.dtype))
        self.bus_cons.copy_(bus_cons.to(device=self.bus_cons.device, dtype=self.bus_cons.dtype))

    def remap_dense_ids(self, dense_ids: torch.Tensor) -> torch.Tensor:
        """Map dense engine token IDs `[0, DENSE_VOCAB_SIZE)` to GPU vocab IDs `[0, VOCAB_SIZE)`."""
        clamped = dense_ids.long().clamp(0, native.DENSE_VOCAB_SIZE - 1)
        return F.embedding(clamped, self.dense_to_vocab.unsqueeze(1)).squeeze(-1)

    def _embed_ids(self, mapped_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        ids = mapped_ids.clamp(0, self.cfg.vocab_size - 1)
        emb = self.id_emb(ids)
        return emb.to(target_dtype) if emb.dtype != target_dtype else emb

    def _lookup_static_sem(self, mapped_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        ids = mapped_ids.clamp(0, VOCAB_SIZE - 1)
        sem = F.embedding(ids, self.static_sem)
        return sem.to(target_dtype) if sem.dtype != target_dtype else sem

    def compile_matchup(self, char_vocab_ids: torch.Tensor) -> MatchupCache:
        """Compile R0 static matchup context `(z_char [B, 6, d], z_matchup [B, d])` from vocab IDs."""
        if char_vocab_ids.ndim != 2 or char_vocab_ids.shape[1] != TOTAL_CHARS_LEN:
            raise ValueError(
                f"compile_matchup expects char_vocab_ids shape [B, {TOTAL_CHARS_LEN}], got {tuple(char_vocab_ids.shape)}"
            )
        bsz = char_vocab_ids.shape[0]
        w_dtype = _compute_dtype(self.token_fc.weight, self.token_fc.weight)
        if self.r0_hypernet is None:
            zeros_c = torch.zeros((bsz, TOTAL_CHARS_LEN, self.cfg.d_model), device=char_vocab_ids.device, dtype=w_dtype)
            zeros_m = torch.zeros((bsz, self.cfg.d_model), device=char_vocab_ids.device, dtype=w_dtype)
            return MatchupCache(z_char=zeros_c, z_matchup=zeros_m)
        id_vec = self._embed_ids(char_vocab_ids, w_dtype)
        sem_vec = self._lookup_static_sem(char_vocab_ids, w_dtype)
        return self.r0_hypernet(id_vec, sem_vec)

    def compile_matchup_from_dense(self, char_dense_ids: torch.Tensor) -> MatchupCache:
        """Convenience wrapper compiling R0 matchup directly from dense engine character IDs `[B, 6]`."""
        return self.compile_matchup(self.remap_dense_ids(char_dense_ids))

    def _init_pair_tensor(
        self,
        core: torch.Tensor,          # [B, 32, d]
        hand_bank_oh: torch.Tensor,  # [B, 10, 5]
    ) -> torch.Tensor:
        assert (
            self.pair_left is not None
            and self.pair_right is not None
            and self.pair_edge_emb is not None
            and self.pair_hand_aff_proj is not None
        )
        bsz = core.shape[0]
        dtype = core.dtype
        h = rms_norm(core)
        z = self.pair_left(h).unsqueeze(2) + self.pair_right(h).unsqueeze(1)  # [B, 32, 32, d_pair]
        e_struct = self.pair_edge_emb(self.core_pair_edge_ids).to(dtype).unsqueeze(0)  # [1, 32, 32, d_pair]

        # Dynamic GPU-only hand-to-target bank affinity (`[B, 10, 5] @ [5, 32] -> [B, 10, 32]`)
        hb = hand_bank_oh.to(dtype) if hand_bank_oh.dtype != dtype else hand_bank_oh
        hand_aff = torch.matmul(hb, self.hand_bank_core_mask.to(dtype))  # [B, 10, 32]
        aff_mat = core.new_zeros((bsz, CORE_TOKENS, CORE_TOKENS, 2))
        aff_mat[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, :, 0] = hand_aff
        aff_mat[:, :, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, 1] = hand_aff.transpose(1, 2)
        return z + e_struct + self.pair_hand_aff_proj(aff_mat)

    def _compute_belief_static(
        self,
        char_vocab_ids: torch.Tensor,
        z_matchup: torch.Tensor | None,
        w_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.belief_static_fc1 is None or self.belief_static_fc2 is None:
            return None
        if z_matchup is not None:
            static_in = z_matchup.to(w_dtype) if z_matchup.dtype != w_dtype else z_matchup
        else:
            id_c = self._embed_ids(char_vocab_ids, w_dtype)
            sem_c = self._lookup_static_sem(char_vocab_ids, w_dtype)
            c_cat = torch.cat((id_c, sem_c), dim=-1)  # [B, 6, 96]
            my_m = c_cat[:, :MY_CHARS_LEN, :].mean(dim=1)
            opp_m = c_cat[:, MY_CHARS_LEN:TOTAL_CHARS_LEN, :].mean(dim=1)
            static_in = torch.cat((my_m, opp_m), dim=-1)  # [B, 192]
        h = F.silu(rms_norm(self.belief_static_fc1(static_in)))
        return self.belief_static_fc2(h).float()

    def encode_backbone(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        need_policy_tensors: bool,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Encode observation into `(ctx, core, ptr_ctx, hand_bank_oh, pair_z, mode_probs, z_matchup, char_vocab_ids)`."""
        bsz = actor_obs.shape[0]
        w_dtype = _compute_dtype(actor_obs, self.token_fc.weight)
        obs = actor_obs.to(w_dtype) if actor_obs.dtype != w_dtype else actor_obs

        # Look up dense->vocab IDs and static semantic priors BEFORE ID dropout so
        # `id_dropout` masks ONLY learned `id_vec`/`eq_vec`, keeping `STATIC_SEM` intact.
        eq_present_4d = (char_equip_ids > 0).to(w_dtype).view(bsz, TOTAL_CHARS_LEN, 4, 1)
        raw_ids_all = torch.cat((token_ids, char_equip_ids), dim=1)  # [B, 120]
        raw_mapped_all = self.remap_dense_ids(raw_ids_all)
        char_vocab_ids = raw_mapped_all[:, :TOTAL_CHARS_LEN]

        tok_keep_3d: torch.Tensor | None = None
        eq_keep_4d: torch.Tensor | None = None

        # PyTorch train-only ID dropout on non-char tokens [6..96] & char_equip_ids [0..24],
        # preserving 0 padding and keeping `STATIC_SEM` intact. Strict no-op in `.eval()`.
        if self.training and self.cfg.id_dropout > 0.0:
            keep_prob = 1.0 - self.cfg.id_dropout
            tok_keep = (
                torch.rand(
                    (bsz, NUM_ENTITY_TOKENS - TOTAL_CHARS_LEN),
                    device=token_ids.device,
                )
                < keep_prob
            )
            tok_keep_3d = tok_keep.to(w_dtype).unsqueeze(-1)
            eq_keep = torch.rand(char_equip_ids.shape, device=char_equip_ids.device) < keep_prob
            eq_keep_4d = eq_keep.to(w_dtype).view(bsz, TOTAL_CHARS_LEN, 4, 1)

        g_feat = obs[:, :GLOBAL_FEAT_DIM]
        t_feat = obs[:, GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM].view(
            bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM
        )

        # Live-Core mask excluding empty pad tokens AND `REGISTER_TOK_IDX` (31)
        core_live = (t_feat[:, :REGISTER_TOK_IDX, 0:1] >= 0.5).to(w_dtype)  # [B, 31, 1]

        # Padding mask for Context 64 (`OPP_DECK_TOK_IDX = 95` is always present)
        ctx_present = t_feat[:, CORE_TOKENS:NUM_ENTITY_TOKENS, 0]
        mask_scale = 1e4 if w_dtype == torch.float16 else 1e9
        ctx_bias = ((ctx_present < 0.5).to(w_dtype) * (-mask_scale)).view(bsz, 1, 1, CONTEXT_TOKENS).contiguous()

        hand_bank_oh_full = t_feat[
            :, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, HAND_BANK_FEAT_START:HAND_BANK_FEAT_END
        ]
        hand_bank_oh = hand_bank_oh_full if need_policy_tensors else None

        g_proj = F.silu(rms_norm(self.global_fc(g_feat)))  # [B, D]

        emb_all = self._embed_ids(raw_mapped_all, w_dtype)
        sem_all = self._lookup_static_sem(raw_mapped_all, w_dtype)
        id_vec = emb_all[:, :NUM_ENTITY_TOKENS, :]
        if tok_keep_3d is not None:
            id_vec = torch.cat(
                (id_vec[:, :TOTAL_CHARS_LEN, :], id_vec[:, TOTAL_CHARS_LEN:, :] * tok_keep_3d),
                dim=1,
            )
        sem_vec = sem_all[:, :NUM_ENTITY_TOKENS, :]
        t_in = torch.cat((t_feat, id_vec, sem_vec), dim=2)  # [B, 96, 120]
        e_tok_raw = F.silu(rms_norm(self.token_fc(t_in)))  # [B, 96, D]

        eq_vec = emb_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :].view(
            bsz, TOTAL_CHARS_LEN, 4, EMB_DIM
        )
        eq_sem = sem_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :].view(
            bsz, TOTAL_CHARS_LEN, 4, STATIC_SEM_DIM
        )
        if eq_keep_4d is not None:
            eq_vec = eq_vec * eq_keep_4d
        slot_vec = self.equip_slot_emb.weight.to(w_dtype).view(1, 1, 4, EMB_DIM)

        # Stack A1 (part 1): Signed cellular-sheaf restriction vs v6 flat sum
        if self.sheaf_equip is not None:
            eq_in = torch.cat((eq_vec + slot_vec, eq_sem), dim=-1)  # [B, 6, 4, 96]
            chars_fused = self.sheaf_equip(e_tok_raw[:, :TOTAL_CHARS_LEN, :], eq_in, eq_present_4d)
        else:
            assert self.char_equip_fc is not None
            char_eq_sum = ((eq_vec + slot_vec) * eq_present_4d).sum(dim=2)
            char_eq_sem_sum = (eq_sem * eq_present_4d).sum(dim=2)
            char_eq_proj = self.char_equip_fc(torch.cat((char_eq_sum, char_eq_sem_sum), dim=2))
            chars_fused = e_tok_raw[:, :TOTAL_CHARS_LEN, :] + char_eq_proj

        core_raw = torch.cat((chars_fused, e_tok_raw[:, TOTAL_CHARS_LEN:CORE_TOKENS, :]), dim=1)
        ctx_tok_raw = e_tok_raw[:, CORE_TOKENS:NUM_ENTITY_TOKENS, :]

        core = core_raw + self.core_pos_emb.weight.to(w_dtype).unsqueeze(0) + g_proj.unsqueeze(1)
        ctx_tok = ctx_tok_raw + self.ctx_pos_emb.weight.to(w_dtype).unsqueeze(0)

        # Stack A2: R0-HyperNet input-only injection into chars [0..6] and REGISTER_TOK_IDX (31) ONLY.
        # Deliberately excludes GLOBAL_CLS_TOK_IDX (29) so `p_win_logit` cannot bypass live board state
        # via a static R0 matchup shortcut (verified in Tier C Round 2 Brier ablation).
        z_matchup_out: torch.Tensor | None = None
        if self.r0_hypernet is not None:
            if matchup_cache is not None:
                z_char, z_matchup = matchup_cache
                if z_char.dtype != w_dtype:
                    z_char = z_char.to(w_dtype)
                if z_matchup.dtype != w_dtype:
                    z_matchup = z_matchup.to(w_dtype)
                if z_char.shape[0] == 1 and bsz > 1:
                    z_char = z_char.expand(bsz, -1, -1)
                    z_matchup = z_matchup.expand(bsz, -1)
            else:
                r0_id = emb_all[:, :TOTAL_CHARS_LEN, :]
                if self.training and self.cfg.id_dropout > 0.0:
                    char_keep = (
                        torch.rand((bsz, TOTAL_CHARS_LEN, 1), device=r0_id.device) < (1.0 - self.cfg.id_dropout)
                    ).to(w_dtype)
                    r0_id = r0_id * char_keep
                z_char, z_matchup = self.r0_hypernet(
                    r0_id,
                    sem_all[:, :TOTAL_CHARS_LEN, :],
                )
            z_matchup_out = z_matchup
            core = torch.cat(
                (
                    core[:, :TOTAL_CHARS_LEN, :] + z_char,
                    core[:, TOTAL_CHARS_LEN:REGISTER_TOK_IDX, :],
                    core[:, REGISTER_TOK_IDX : REGISTER_TOK_IDX + 1, :] + z_matchup.unsqueeze(1),
                ),
                dim=1,
            )

        # Stack A1 (part 2): Bus Incidence Message Pass over Core 32
        if self.sheaf_bus is not None:
            core_present_32 = (t_feat[:, :CORE_TOKENS, 0:1] >= 0.5).to(w_dtype)
            core = self.sheaf_bus(
                core,
                raw_mapped_all[:, :CORE_TOKENS],
                core_present_32,
                self.bus_prod,
                self.bus_cons,
            )

        # Stack A5: ADT Guard-Gated Tactical Mode Control
        mode_probs: torch.Tensor | None = None
        ffn_mods: list[torch.Tensor] | None = None
        if self.adt_mode_router is not None and self.adt_mod is not None:
            mode_logits = self.adt_mode_router(rms_norm(core[:, GLOBAL_CLS_TOK_IDX, :])).float()
            mode_probs = F.softmax(mode_logits, dim=-1)  # [B, M] FP32
            q_mod = mode_probs.to(w_dtype)
            ffn_mods = [1.0 + 0.5 * torch.tanh(mod_lin(q_mod)) for mod_lin in self.adt_mod]

        # Stack A4: Compact Pair Track init
        pair_z: torch.Tensor | None = None
        if self.cfg.use_mini_evoformer:
            pair_z = self._init_pair_tensor(core, hand_bank_oh_full)

        # Shared Context 64 K/V projected + QK-Normed once before the L blocks
        kc_raw, vc_raw = self.cross_kv(rms_norm(ctx_tok)).chunk(2, dim=-1)
        k_ctx = rms_norm(kc_raw.view(bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim)).transpose(1, 2)
        v_ctx = vc_raw.view(bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim).transpose(1, 2)

        n_blocks = len(self.blocks)
        last_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        for i, blk in enumerate(self.blocks):
            core, kv_opt = blk(
                core,
                k_ctx,
                v_ctx,
                ctx_bias,
                return_kv=(need_policy_tensors and i + 1 == n_blocks),
                ffn_mod=(ffn_mods[i] if ffn_mods is not None else None),
            )
            if kv_opt is not None:
                last_self_kv = kv_opt
            if self.evo_blocks is not None and pair_z is not None and i in self._evo_schedule:
                for evo_idx in self._evo_schedule[i]:
                    core, pair_z = self.evo_blocks[evo_idx](core, pair_z)

        ptr_ctx: torch.Tensor | None = None
        if need_policy_tensors:
            assert last_self_kv is not None, "last block must execute self-attention for reused-KV ptr_ctx"
            k_last, v_last = last_self_kv
            d = core.shape[-1]
            ptr_ctx_raw = ctx_tok[:, :PTR_CTX_LEN, :]
            h_p = rms_norm(ptr_ctx_raw)
            q_p = rms_norm(self.ptr_ctx_q(h_p).view(bsz, PTR_CTX_LEN, self.n_heads, self.head_dim)).transpose(1, 2)
            p_out = _self_attention(q_p, k_last, v_last, self.cfg.attn_backend).transpose(1, 2)
            p_gate = torch.sigmoid(self.ptr_ctx_gate(h_p)).unsqueeze(-1)
            ptr_ctx = ptr_ctx_raw + self.ptr_ctx_o((p_out * p_gate).reshape(bsz, PTR_CTX_LEN, d))

        cls_tok = core[:, GLOBAL_CLS_TOK_IDX, :]
        core_live_sum = (core[:, :REGISTER_TOK_IDX, :] * core_live).sum(dim=1)
        core_live_denom = core_live.sum(dim=1).clamp_min(1.0)
        core_mean = core_live_sum / core_live_denom
        ctx = F.silu(rms_norm(self.ctx_fc(torch.cat((cls_tok, core_mean, g_proj), dim=1))))

        if need_policy_tensors:
            return ctx, core, ptr_ctx, hand_bank_oh, pair_z, mode_probs, z_matchup_out, char_vocab_ids
        return ctx, None, None, None, None, mode_probs, z_matchup_out, char_vocab_ids

    def _apply_actor_h3(self, ctx: torch.Tensor) -> torch.Tensor:
        h = ctx
        for blk in self.actor_h3:
            h = blk(h)
        return h

    def policy_from_backbone(
        self,
        ctx_h3: torch.Tensor,
        core_out: torch.Tensor,
        ptr_ctx: torch.Tensor,
        hand_bank_oh: torch.Tensor,
        action_mask: torch.Tensor,
        pair_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = ctx_h3.shape[0]
        w_dtype = _compute_dtype(ctx_h3, self.ptr_card_q.weight)

        my_chars = core_out[:, MY_CHARS_TOK_START : MY_CHARS_TOK_START + MY_CHARS_LEN, :]
        opp_chars = core_out[:, OPP_CHARS_TOK_START : OPP_CHARS_TOK_START + OPP_CHARS_LEN, :]
        my_hands = core_out[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, :]
        active_skills = core_out[:, ACTIVE_SKILLS_TOK_START : ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN, :]
        my_supports = core_out[:, MY_SUPPORTS_TOK_START : MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN, :]
        opp_summons = core_out[:, OPP_SUMMONS_TOK_START : OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN, :]
        select_cands = ptr_ctx[:, SELECT_CANDS_CTX_START : SELECT_CANDS_CTX_START + SELECT_CANDS_LEN, :]
        my_summons = ptr_ctx[:, MY_SUMMONS_CTX_START : MY_SUMMONS_CTX_START + MY_SUMMONS_LEN, :]

        sw_logits = self.ptr_switch(my_chars).squeeze(-1)  # [B, 3]
        skill_all = self.ptr_skill(active_skills).squeeze(-1)  # [B, 5]
        skill_logits = skill_all[:, :INNATE_SKILLS_LEN]
        tech_logit = skill_all[:, INNATE_SKILLS_LEN:]

        hand_scalars = self.ptr_hand_scalars(my_hands)  # [B, 10, 2]
        play_notarget = hand_scalars[:, :, 0:1]
        tune_logits = hand_scalars[:, :, 1]

        q_card = self.ptr_card_q(my_hands)  # [B, 10, 32]
        zeros_1 = torch.zeros((bsz, 1, PTR_DIM), device=q_card.device, dtype=q_card.dtype)
        k_my_char = torch.cat((self.ptr_my_char_k(my_chars), zeros_1), dim=1)
        k_opp_char = torch.cat((self.ptr_opp_char_k(opp_chars), zeros_1), dim=1)
        k_my_supp = self.ptr_my_supp_k(my_supports)
        k_my_summ = self.ptr_my_summ_k(my_summons)
        k_opp_summ = self.ptr_opp_summ_k(opp_summons)

        # Fused 1-BMM 5-bank target pointer ([B, 10, 32] x [B, 32, 20] -> [B, 10, 5, 4])
        k_all = torch.cat((k_my_char, k_opp_char, k_my_supp, k_my_summ, k_opp_summ), dim=1)
        s_all = (torch.bmm(q_card, k_all.transpose(1, 2)) * self.ptr_scale).view(
            bsz, MY_HANDS_LEN, 5, 4
        )

        # Stack A4 optional pair-aware residual to the 5-bank PlayCard pointer
        if self.pair_play_head is not None and pair_z is not None:
            z_hand = pair_z[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, :, :]
            z_scores = self.pair_play_head(z_hand).squeeze(-1)  # [B, 10, 32]
            z0 = torch.zeros((bsz, MY_HANDS_LEN, 1), device=z_scores.device, dtype=z_scores.dtype)
            z4 = torch.zeros((bsz, MY_HANDS_LEN, 4), device=z_scores.device, dtype=z_scores.dtype)
            b0 = torch.cat((z_scores[:, :, MY_CHARS_TOK_START : MY_CHARS_TOK_START + MY_CHARS_LEN], z0), dim=-1)
            b1 = torch.cat((z_scores[:, :, OPP_CHARS_TOK_START : OPP_CHARS_TOK_START + OPP_CHARS_LEN], z0), dim=-1)
            b2 = z_scores[:, :, MY_SUPPORTS_TOK_START : MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN]
            b4 = z_scores[:, :, OPP_SUMMONS_TOK_START : OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN]
            pair_s_all = torch.stack((b0, b1, b2, z4, b4), dim=2)  # [B, 10, 5, 4]
            s_all = s_all + pair_s_all

        hb = hand_bank_oh.to(w_dtype) if hand_bank_oh.dtype != w_dtype else hand_bank_oh
        target_scores = (s_all * hb.unsqueeze(-1)).sum(dim=2)
        play_logits = torch.cat((play_notarget, target_scores), dim=2).reshape(
            bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD
        )

        head_meta = self.head_meta(ctx_h3)  # [B, 23]
        declare_end_logit = head_meta[:, 0:1]

        mull_w = self.ptr_mulligan(my_hands[:, :MULLIGAN_HAND_LEN, :]).squeeze(-1)
        mull_bits = self.mulligan_bits.to(mull_w.dtype)
        mulligan_logits = mull_w @ mull_bits + head_meta[:, 1:2]

        reroll_logits = head_meta[:, 2:18]

        sel_q = self.ptr_select_q(ctx_h3).unsqueeze(1)
        sel_k = self.ptr_select_k(select_cands)
        sel_ptr = (torch.bmm(sel_q, sel_k.transpose(1, 2)) * self.ptr_scale).squeeze(1)
        select_logits = sel_ptr + head_meta[:, 18:23]

        logits = torch.cat(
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
        penalty = (action_mask.float() - 1.0) * 1e9
        return F.log_softmax(logits + penalty, dim=1)

    def _oracle_critic_hidden(self, ctx: torch.Tensor, priv_vec: torch.Tensor) -> torch.Tensor:
        pv = priv_vec.to(ctx.dtype) if priv_vec.dtype != ctx.dtype else priv_vec
        v_h = F.silu(rms_norm(self.critic_fc1(torch.cat((ctx, pv), dim=1))))
        for blk in self.critic_h3:
            v_h = blk(v_h)
        return v_h

    def _apply_critic_opp_hand(
        self,
        v_h: torch.Tensor,
        opp_hand_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            not self.cfg.use_critic_opp_hand
            or opp_hand_ids is None
            or self.critic_opp_hand_fc is None
            or self.critic_opp_hand_proj is None
        ):
            return v_h
        mapped = self.remap_dense_ids(opp_hand_ids)
        valid = (opp_hand_ids > 0).unsqueeze(-1).to(v_h.dtype)
        id_vec = self._embed_ids(mapped, v_h.dtype)
        # Align `id_dropout` with actor tokens/equip: zero `id_emb` directly while keeping `static_sem` intact.
        if self.training and self.cfg.id_dropout > 0.0:
            keep = (
                torch.rand(mapped.shape, device=mapped.device, dtype=torch.float32)
                >= self.cfg.id_dropout
            ).to(v_h.dtype).unsqueeze(-1)
            id_vec = id_vec * keep
        oh_emb = torch.cat((id_vec, self._lookup_static_sem(mapped, v_h.dtype)), dim=-1)
        denom = valid.sum(dim=1).clamp_min(1.0)
        oh_pool = (oh_emb * valid).sum(dim=1) / denom
        has_any = (valid.sum(dim=1) > 0.5).to(v_h.dtype)
        return v_h + has_any * self.critic_opp_hand_proj(
            F.silu(rms_norm(self.critic_opp_hand_fc(oh_pool)))
        )

    def _oracle_heads(
        self,
        ctx: torch.Tensor,
        priv_vec: torch.Tensor,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_h = self._oracle_critic_hidden(ctx, priv_vec)
        v_h_hl = self._apply_critic_opp_hand(v_h, opp_hand_ids)
        return self.critic_hl(v_h_hl).float(), self.critic_win(v_h).squeeze(-1).float()

    def _oracle_hl_only(
        self,
        ctx: torch.Tensor,
        priv_vec: torch.Tensor,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_h = self._oracle_critic_hidden(ctx, priv_vec)
        v_h_hl = self._apply_critic_opp_hand(v_h, opp_hand_ids)
        return self.critic_hl(v_h_hl).float()

    def _oracle_win_only(self, ctx: torch.Tensor, priv_vec: torch.Tensor) -> torch.Tensor:
        v_h = self._oracle_critic_hidden(ctx, priv_vec)
        return self.critic_win(v_h).squeeze(-1).float()

    def _hl_expected_scalar(self, v_oracle_logits_f32: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(v_oracle_logits_f32, dim=1)
        return (probs * self.hl_bin_centers.unsqueeze(0)).sum(dim=1)

    def _pwin_logit(self, ctx_h3: torch.Tensor) -> torch.Tensor:
        h = F.silu(rms_norm(self.pwin_fc1(ctx_h3)))
        return self.pwin_fc2(h).squeeze(-1).float()

    def _belief(self, ctx_h3: torch.Tensor) -> torch.Tensor:
        h = F.silu(rms_norm(self.belief_fc1(ctx_h3)))
        return self.belief_fc2(h).float()

    def forward_policy(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh, pair_z, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True, matchup_cache=matchup_cache
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask, pair_z=pair_z)
        return lp, ctx

    def forward_bootstrap(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, _, _, _, _, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, False, matchup_cache=matchup_cache
        )
        ctx_h3 = self._apply_actor_h3(ctx)
        v_logits = self._oracle_hl_only(ctx, critic_priv, opp_hand_ids=opp_hand_ids)
        return self._hl_expected_scalar(v_logits), torch.sigmoid(self._pwin_logit(ctx_h3))

    def forward_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(oracle_win_logit [B], p_win_logit [B])` for deferred exact-MC supervision."""
        ctx, _, _, _, _, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, False, matchup_cache=matchup_cache
        )
        ctx_h3 = self._apply_actor_h3(ctx)
        return self._oracle_win_only(ctx, critic_priv), self._pwin_logit(ctx_h3)

    def forward_value_and_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(v_oracle_logits [B, 31], oracle_win_logit [B], p_win_logit [B])`."""
        ctx, _, _, _, _, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, False, matchup_cache=matchup_cache
        )
        ctx_h3 = self._apply_actor_h3(ctx)
        v_logits, ow_logit = self._oracle_heads(ctx, critic_priv, opp_hand_ids=opp_hand_ids)
        return v_logits, ow_logit, self._pwin_logit(ctx_h3)

    def forward_rollout(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh, pair_z, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True, matchup_cache=matchup_cache
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask, pair_z=pair_z)
        v_logits = self._oracle_hl_only(ctx, critic_priv, opp_hand_ids=opp_hand_ids)
        v_oracle = self._hl_expected_scalar(v_logits)
        p_win_prob = torch.sigmoid(self._pwin_logit(ctx_h3))
        return lp, v_oracle, p_win_prob

    def forward_search(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(log_probs [B, 122], value [B])` where `value = 2 * sigmoid(p_win_logit) - 1`."""
        ctx, core_out, ptr_ctx, hand_bank_oh, pair_z, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True, matchup_cache=matchup_cache
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask, pair_z=pair_z)
        value = torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0
        return lp, value

    def forward_search_with_belief(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh, pair_z, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True, matchup_cache=matchup_cache
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask, pair_z=pair_z)
        value = torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0
        belief = self._belief(ctx_h3)
        return lp, value, belief

    def forward_search_with_oracle(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh, pair_z, _, _, _ = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True, matchup_cache=matchup_cache
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask, pair_z=pair_z)
        p_win_val = torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0
        oracle_win_val = torch.sigmoid(self._oracle_win_only(ctx, critic_priv)) * 2.0 - 1.0
        return lp, p_win_val, oracle_win_val

    def forward_all(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        matchup_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> ForwardAllV7Out:
        ctx, core_out, ptr_ctx, hand_bank_oh, pair_z, mode_probs, z_matchup, char_vocab_ids = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True, matchup_cache=matchup_cache
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask, pair_z=pair_z)
        v_oracle_logits, oracle_win_logit = self._oracle_heads(ctx, critic_priv, opp_hand_ids=opp_hand_ids)
        p_win_logit = self._pwin_logit(ctx_h3)
        belief_pred = self._belief(ctx_h3)

        aux_eor_hp = self.aux_eor_hp(ctx).squeeze(-1).float()
        aux_eor_ko = self.aux_eor_ko(ctx).float()
        aux_char_surv = self.aux_char_surv(core_out[:, :TOTAL_CHARS_LEN, :]).squeeze(-1).float()

        belief_static: torch.Tensor | None = None
        log_bf: torch.Tensor | None = None
        hji_cbf: torch.Tensor | None = None
        pmp_lambda: torch.Tensor | None = None
        v_jump: torch.Tensor | None = None

        if self.cfg.use_structured_heads:
            assert (
                self.hji_cbf_head is not None
                and self.pmp_lambda_head is not None
                and self.v_jump_head is not None
            )
            w_dtype = _compute_dtype(ctx_h3, self.hji_cbf_head.weight)
            belief_static = self._compute_belief_static(char_vocab_ids, z_matchup, w_dtype)
            assert belief_static is not None
            log_bf = belief_pred - belief_static
            hji_cbf = self.hji_cbf_head(ctx_h3).float()
            pmp_lambda = F.softplus(self.pmp_lambda_head(ctx_h3).float())
            v_jump = self.v_jump_head(ctx_h3).squeeze(-1).float()

        return ForwardAllV7Out(
            log_probs=lp,
            v_oracle_logits=v_oracle_logits,
            oracle_win_logit=oracle_win_logit,
            p_win_logit=p_win_logit,
            belief_pred=belief_pred,
            aux_eor_hp=aux_eor_hp,
            aux_eor_ko=aux_eor_ko,
            aux_char_surv=aux_char_surv,
            mode_probs=mode_probs,
            belief_static=belief_static,
            log_bf=log_bf,
            hji_cbf=hji_cbf,
            pmp_lambda=pmp_lambda,
            v_jump=v_jump,
        )


def export_safetensors_v7(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    cfg: RetaimNetV7Config,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Atomically write FP32 PyTorch v7 weights + fail-closed architecture metadata to `.safetensors`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    clean = {
        k.removeprefix("_orig_mod."): v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in state_dict.items()
        if not k.removeprefix("_orig_mod.").startswith("critic_opp_hand_")
    }
    st_save_file(clean, str(tmp), metadata=cfg.metadata_dict())
    os.replace(tmp, p)


def load_and_verify_safetensors_v7(
    path: str | Path,
    cfg: RetaimNetV7Config,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Load a v7 `.safetensors` checkpoint and fail-closed validate all architecture toggles & dims."""
    expected = cfg.metadata_dict()
    p = Path(path)
    with safe_open(str(p), framework="pt", device=str(device)) as f:
        meta = f.metadata() or {}
        required_keys = (
            "arch",
            "vocab_hash",
            "dims",
            "d_model",
            "n_heads",
            "n_layers",
            "use_relu_sq",
            "ffn_mult",
            "actor_h3_blocks",
            "critic_h3_blocks",
            "use_sheaf_bus",
            "use_r0_hypernet",
            "use_sheaf_sdpa",
            "use_mini_evoformer",
            "use_adt_modes",
            "use_structured_heads",
            "bus_channels",
            "r0_d_model",
            "r0_n_heads",
            "r0_n_layers",
            "pair_dim",
            "adt_num_modes",
        )
        for key in required_keys:
            got = meta.get(key)
            exp = expected[key]
            if got != exp:
                raise ValueError(
                    f"Safetensors v7 metadata mismatch for `{key}` in {p}: got={got!r} expected={exp!r}"
                )
        state_dict: dict[str, torch.Tensor] = {}
        for k in f.keys():  # noqa: SIM118
            t = f.get_tensor(k)
            if dtype is not None and t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype=dtype)
            state_dict[k] = t
    return state_dict


__all__ = [
    "ACTION_SPACE_SIZE",
    "ACTOR_OBS_DIM",
    "ADT_NUM_MODES",
    "ARCH_V7_NAME",
    "BUS_CHANNELS",
    "CHAR_EQUIP_SLOTS",
    "HJI_CBF_DIM",
    "NUM_ENTITY_TOKENS",
    "PAIR_DIM",
    "PMP_DICE_LANES",
    "PRIVILEGED_DIM",
    "R0_D_MODEL",
    "R0_N_HEADS",
    "R0_N_LAYERS",
    "BusIncidencePass",
    "ForwardAllV7Out",
    "HybridBlockV7",
    "MatchupCache",
    "MiniEvoformerBlock",
    "R0HyperNet",
    "RetaimNetV7",
    "RetaimNetV7Config",
    "SheafEquipRestriction",
    "adt_dwell_js_loss",
    "adt_mode_entropy",
    "apply_givens",
    "apply_givens_transpose",
    "compute_givens_cs",
    "evoformer_schedule",
    "expectile_loss",
    "export_safetensors_v7",
    "load_and_verify_safetensors_v7",
]
