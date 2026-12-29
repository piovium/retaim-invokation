# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""`RetaimNetV9` (`v9-Base` / `v9-Deep` / `v9-FastVal`) GTS-Core architecture.

Combines:
- `GTS-IR-Net` (optional; default OFF in Arm B / locked `v9-Deep`; baked to **0.000 ms** serving overhead when enabled).
- Full `96 -> 32-ch -> Core 32` `GTS-Sheaf-Bus` (`FullBus96Pass`) with `(prio_side, zone_prio, fifo)`.
- Lean `R0-DeckCompiler [30]` (6-char `R0HyperNet` + 1-hop Deck Bus + `4x30` cross-attention).
- `v9-Deep`: `L=8, 3C+4S+8F` explicit schedule (+ optional Kimi Block-Delta `AttnRes (G=4)`, default OFF in locked `v9-Deep`).
- GEMM-fused `ADT([cls, z_speed])` FFN modulation in `[0.5, 1.5]`.
- FP32 Radial Soft-Cap `e / sqrt(1 + ||e||^2 / R^2)` (baked on export so Burn/Metal incur zero cost).
- Zero PPO drift (`id_dropout=0.0` in PPO/rollout/eval); hash-correlated hierarchical `id_dropout`
  strictly for PPG/aux passes.
- Prunes dead v7 heads (`pmp_lambda`, `hji_cbf`, `v_jump`); adds training-only `critic_win_iaac`,
  `nrs_head`, `r0_speed_head`, `r0_first_ko_head`, and `r0_duel_oracle_head`.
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
from . import _schema
from .gts_ir_net import GtsIrData, GtsIrNet, export_gts_encoder_sidecar
from .model import (
    ACTION_SPACE_SIZE,
    ACTIVE_SKILLS_ALL_LEN,
    ACTIVE_SKILLS_TOK_START,
    ACTOR_OBS_DIM,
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
from .model_v7 import (
    ADT_NUM_MODES,
    BUS_CHANNELS,
    R0_D_MODEL,
    R0_N_HEADS,
    R0_N_LAYERS,
    R0HyperNet,
    SheafEquipRestriction,
    _build_default_bus_tables,
)

ARCH_V9_NAME = "v9.0-gts-core"
MY_DECK_SLOTS = int(native.MY_DECK_SLOTS)  # 30
MY_DECK_TOK_IDX = int(_schema.MY_DECK_TOK_IDX)  # 30
R0_SPEED_DIM = 64
NRS_AUX_DIM = 8

_V9_DEEP_L8_SCHEDULE: tuple[tuple[bool, bool], ...] = (
    (True, True),    # L0 [CSF]
    (False, False),  # L1 [F]
    (False, True),   # L2 [SF]
    (True, False),   # L3 [CF]
    (False, True),   # L4 [SF]
    (False, False),  # L5 [F]
    (True, False),   # L6 [CF]
    (False, True),   # L7 [SF]
)

_V9_DEEP_L10_SCHEDULE: tuple[tuple[bool, bool], ...] = (
    (True, True),    # L0 [CSF]
    (False, False),  # L1 [F]
    (False, True),   # L2 [SF]
    (True, False),   # L3 [CF]
    (False, True),   # L4 [SF]
    (False, False),  # L5 [F]
    (False, True),   # L6 [SF]
    (True, False),   # L7 [CF]
    (False, False),  # L8 [F]
    (False, True),   # L9 [SF]
)

_TRAIN_ONLY_EXPORT_PREFIXES = (
    "gts_encoder.",
    "critic_opp_hand_",
    "critic_win_iaac.",
    "nrs_head.",
    "r0_speed_head.",
    "r0_first_ko_head.",
    "r0_duel_oracle_head.",
)


def layer_schedule_v9(layer: int, n_layers: int) -> tuple[bool, bool]:
    """Explicit `3C+4S+8F` schedule for `L=8` and `3C+5S+10F` for `L=10`;
    falls back to `Alt-A1-Fixed` (`2C`) otherwise.
    Any new non-8 `L` arm MUST be updated in lockstep in Burn and Metal `layer_schedule_v9`."""
    if n_layers == 8:
        return _V9_DEEP_L8_SCHEDULE[layer]
    if n_layers == 10:
        return _V9_DEEP_L10_SCHEDULE[layer]
    return layer_schedule(layer, n_layers)


def radial_soft_cap(e: torch.Tensor, radius: float = 1.5) -> torch.Tensor:
    """FP32 norm-preserving radial soft-cap `e / sqrt(1 + ||e||_2^2 / R^2)`."""
    if radius <= 0.0:
        return e
    ef = e.float()
    inv_r2 = 1.0 / (radius * radius)
    scale = torch.rsqrt(1.0 + (ef * ef).sum(dim=-1, keepdim=True) * inv_r2)
    return (ef * scale).to(dtype=e.dtype)


def invert_radial_soft_cap(e_capped: torch.Tensor, radius: float = 1.5) -> torch.Tensor:
    """FP32 inverse of `radial_soft_cap`: `e_capped / sqrt(max(1 - ||e_capped||_2^2 / R^2, 1e-4))`."""
    if radius <= 0.0:
        return e_capped
    ef = e_capped.float()
    inv_r2 = 1.0 / (radius * radius)
    denom_sq = (1.0 - (ef * ef).sum(dim=-1, keepdim=True) * inv_r2).clamp_min(1e-4)
    return (ef * torch.rsqrt(denom_sq)).to(dtype=e_capped.dtype)


def _hash_id_keep(
    vocab_ids: torch.Tensor,
    salt: int | torch.Tensor,
    drop_prob: float,
) -> torch.Tensor:
    """Deterministic hash-correlated keep mask keyed by `vocab_id` (0 padding always kept)."""
    if drop_prob <= 0.0:
        return torch.ones_like(vocab_ids, dtype=torch.bool)
    salt_val: int | torch.Tensor = salt if isinstance(salt, torch.Tensor) else int(salt)
    h = (vocab_ids.long() * 2654435761) ^ salt_val
    u = h.bitwise_and(0xFFFF).to(dtype=torch.float32) * (1.0 / 65536.0)
    return (u >= drop_prob) | (vocab_ids == 0)


def _build_bus96_prio_feat(schema_version: int = 9) -> torch.Tensor:
    """Build deterministic `[96, 3]` `(prio_side, zone_prio, fifo)` table over `_schema` slots."""
    out = torch.zeros((NUM_ENTITY_TOKENS, 3), dtype=torch.float32)

    def _fill(start: int, length: int, side: float, zone_prio: float, fifo: bool = False) -> None:
        for i in range(length):
            out[start + i, 0] = side
            out[start + i, 1] = zone_prio
            out[start + i, 2] = (i / max(1, length - 1)) if (fifo and length > 1) else 0.0

    _fill(_schema.MY_CHARS_TOK_START, MY_CHARS_LEN, 1.0, 1.0, fifo=True)
    _fill(_schema.OPP_CHARS_TOK_START, OPP_CHARS_LEN, -1.0, 1.0, fifo=True)
    _fill(_schema.MY_HANDS_TOK_START, MY_HANDS_LEN, 1.0, 0.3, fifo=True)
    _fill(_schema.ACTIVE_SKILLS_TOK_START, ACTIVE_SKILLS_ALL_LEN, 1.0, 0.9, fifo=True)
    _fill(_schema.MY_SUPPORTS_TOK_START, MY_SUPPORTS_LEN, 1.0, 0.6, fifo=True)
    _fill(_schema.OPP_SUMMONS_TOK_START, OPP_SUMMONS_LEN, -1.0, 0.5, fifo=True)
    _fill(_schema.GLOBAL_CLS_TOK_IDX, 1, 0.0, 0.0)
    _fill(_schema.MY_DECK_TOK_IDX, 1, 1.0, 0.1)
    _fill(_schema.REGISTER_TOK_IDX, 1, 0.0, 0.0)
    _fill(_schema.SELECT_CANDS_TOK_START, SELECT_CANDS_LEN, 1.0, 0.2, fifo=True)
    _fill(_schema.MY_SUMMONS_TOK_START, MY_SUMMONS_LEN, 1.0, 0.5, fifo=True)
    _fill(_schema.OPP_SUPPORTS_TOK_START, 4, -1.0, 0.6, fifo=True)
    _fill(_schema.OPP_ACTIVE_SKILLS_TOK_START, 4, -1.0, 0.85, fifo=True)
    _fill(_schema.MY_COMBAT_STATUS_TOK_START, 8, 1.0, 0.75, fifo=True)
    _fill(_schema.OPP_COMBAT_STATUS_TOK_START, 8, -1.0, 0.75, fifo=True)
    _fill(_schema.MY_CHAR_STATUS_TOK_START, 6, 1.0, 0.7, fifo=True)
    _fill(_schema.OPP_CHAR_STATUS_TOK_START, 6, -1.0, 0.7, fifo=True)
    _fill(_schema.OPP_KNOWN_HAND_TOK_START, 4, -1.0, 0.25, fifo=True)
    if schema_version == 10:
        _fill(int(native.V10_MY_STANDBY_BURSTS_TOK_START), 2, 1.0, 0.9, fifo=True)
        _fill(int(native.V10_OPP_STANDBY_BURSTS_TOK_START), 2, -1.0, 0.85, fifo=True)
        _fill(int(native.V10_HISTORY_TOK_START), 10, 0.0, -0.2, fifo=True)
    else:
        _fill(_schema.HISTORY_TOK_START, 14, 0.0, -0.2, fifo=True)
    _fill(_schema.OPP_DECK_TOK_IDX, 1, -1.0, 0.1)
    return out


class MatchupCacheV9(NamedTuple):
    """Cached R0-DeckCompiler representation (`0.00 ms` amortized leaf cost)."""

    z_char: torch.Tensor     # [B, 6, d]
    z_matchup: torch.Tensor  # [B, d]
    z_deck: torch.Tensor     # [B, d]
    z_speed: torch.Tensor    # [B, 64]


class ForwardAllV9Out(NamedTuple):
    """Full training output tuple for `RetaimNetV9`."""

    log_probs: torch.Tensor             # [B, 122] FP32
    v_oracle_logits: torch.Tensor       # [B, 31]  FP32
    oracle_win_logit: torch.Tensor      # [B]      FP32
    oracle_win_iaac_logit: torch.Tensor # [B]      FP32 (training-only IAAC)
    p_win_logit: torch.Tensor           # [B]      FP32
    belief_pred: torch.Tensor           # [B, privileged_dim] FP32
    belief_static: torch.Tensor | None  # [B, privileged_dim] FP32
    log_bf: torch.Tensor | None         # [B, privileged_dim] FP32
    mode_probs: torch.Tensor | None     # [B, 4]   FP32
    aux_eor_hp: torch.Tensor            # [B]      FP32
    aux_eor_ko: torch.Tensor            # [B, 2]   FP32
    aux_char_surv: torch.Tensor         # [B, 6]   FP32
    nrs_pred: torch.Tensor              # [B, 8]   FP32
    r0_speed_pred: torch.Tensor | None      # [B]      FP32 (when include_r0_heads=True)
    r0_first_ko_logits: torch.Tensor | None # [B, 3]   FP32 (when include_r0_heads=True)
    r0_duel_oracle_logit: torch.Tensor | None # [B]    FP32 (when include_r0_heads=True)
    ir_hidden: torch.Tensor | None      # [v_act, d_ir] when `use_live_encoder=True`


@dataclass(frozen=True)
class RetaimNetV9Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 8
    use_relu_sq: bool = True
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    attn_backend: str = "hybrid"  # "hybrid" | "efficient" | "sdpa" | "flex" | "math"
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
    bus_channels: int = BUS_CHANNELS
    r0_d_model: int = R0_D_MODEL
    r0_n_heads: int = R0_N_HEADS
    r0_n_layers: int = R0_N_LAYERS
    adt_num_modes: int = ADT_NUM_MODES
    use_critic_opp_hand: bool = True  # training-only IAAC; stripped on serving export
    schema_version: int = 9
    privileged_dim: int = PRIVILEGED_DIM
    use_v10_bus_tables: bool = False

    @classmethod
    def v9_base(cls, **overrides) -> RetaimNetV9Config:
        base = {"n_layers": 6, "use_block_attnres": False}
        base.update(overrides)
        return cls(**base)

    @classmethod
    def v9_deep(cls, **overrides) -> RetaimNetV9Config:
        base = {"n_layers": 8, "use_block_attnres": True, "attnres_groups": 4}
        base.update(overrides)
        return cls(**base)

    @classmethod
    def v9_fast_val(cls, **overrides) -> RetaimNetV9Config:
        base = {"d_model": 256, "n_heads": 4, "n_layers": 4, "use_block_attnres": False}
        base.update(overrides)
        return cls(**base)

    def metadata_dict(
        self,
        *,
        id_emb_baked: bool = False,
        gts_ir_schema_hash: int | None = None,
        vocab_prefix_hash: int | None = None,
        vocab_hash: str | None = None,
        vocab_active_len: int | None = None,
        schema_hash: str | None = None,
        threat_bucket_prefix_hash: str | None = None,
        gts_bus_prefix_hash: str | None = None,
    ) -> dict[str, str]:
        schema_h = (
            f"{gts_ir_schema_hash:#018x}"
            if gts_ir_schema_hash is not None
            else str(native.GTS_IR_SCHEMA_HASH_HEX)
        )
        prefix_h = (
            f"{vocab_prefix_hash:#018x}"
            if vocab_prefix_hash is not None
            else str(native.VOCAB_PREFIX_HASH_HEX)
        )
        vh = vocab_hash if vocab_hash is not None else str(native.VOCAB_HASH_HEX)
        val_len = vocab_active_len if vocab_active_len is not None else (int(native.VOCAB_ACTIVE_LEN) + 1)
        enc_schema_h = (
            schema_hash
            if schema_hash is not None
            else (
                f"{int(native.V10_SCHEMA_HASH):#018x}"
                if self.schema_version == 10
                else f"{int(native.SCHEMA_HASH):#018x}"
            )
        )
        tb_ph = (
            threat_bucket_prefix_hash
            if threat_bucket_prefix_hash is not None
            else str(native.THREAT_BUCKET_PREFIX_HASH_HEX)
        )
        use_v10_bus = self.use_v10_bus_tables or self.schema_version == 10
        bus_ph = (
            gts_bus_prefix_hash
            if gts_bus_prefix_hash is not None
            else (
                str(native.GTS_BUS_V10_PREFIX_HASH_HEX)
                if use_v10_bus
                else str(native.GTS_BUS_V9_PREFIX_HASH_HEX)
            )
        )
        dims_str = (
            SAFETENSORS_DIMS_STR
            if (self.schema_version == 9 and self.privileged_dim == PRIVILEGED_DIM and not self.use_v10_bus_tables)
            else f"{ACTOR_OBS_DIM},{NUM_ENTITY_TOKENS},{TOKEN_FEAT_DIM},{ACTION_SPACE_SIZE},{self.privileged_dim},{STATIC_SEM_DIM}"
        )
        meta = {
            "arch": ARCH_V9_NAME,
            "vocab_hash": vh,
            "vocab_prefix_hash": prefix_h,
            "vocab_active_len": str(val_len),
            "gts_ir_schema_hash": schema_h,
            "schema_hash": enc_schema_h,
            "threat_bucket_prefix_hash": tb_ph,
            "gts_bus_prefix_hash": bus_ph,
            "dims": dims_str,
            "d_model": str(self.d_model),
            "n_heads": str(self.n_heads),
            "n_layers": str(self.n_layers),
            "use_relu_sq": "true" if self.use_relu_sq else "false",
            "ffn_mult": str(self.ffn_mult),
            "actor_h3_blocks": str(self.actor_h3_blocks),
            "critic_h3_blocks": str(self.critic_h3_blocks),
            "use_gts_ir_net": "true" if self.use_gts_ir_net else "false",
            "use_block_attnres": "true" if self.use_block_attnres else "false",
            "attnres_groups": str(self.attnres_groups),
            "use_full_bus96": "true" if self.use_full_bus96 else "false",
            "use_r0_deck_compiler": "true" if self.use_r0_deck_compiler else "false",
            "use_adt_modes": "true" if self.use_adt_modes else "false",
            "bus_channels": str(self.bus_channels),
            "r0_d_model": str(self.r0_d_model),
            "r0_n_heads": str(self.r0_n_heads),
            "r0_n_layers": str(self.r0_n_layers),
            "adt_num_modes": str(self.adt_num_modes),
            "id_soft_cap_radius": str(self.id_soft_cap_radius),
            "id_emb_baked": "true" if id_emb_baked else "false",
            "weight_layout": "pytorch",
        }
        if self.schema_version != 9:
            meta["schema_version"] = str(self.schema_version)
        if not self.use_sheaf_equip:
            meta["use_sheaf_equip"] = "false"
        if self.use_simple_deck_pool:
            meta["use_simple_deck_pool"] = "true"
        if self.use_isotropic_96:
            meta["use_isotropic_96"] = "true"
        if self.use_peri_ln:
            meta["use_peri_ln"] = "true"
        return meta


class FullBus96Pass(nn.Module):
    """Full `96 -> 32-ch -> Core 32` Bus incidence pass with `(prio_side, zone_prio, fifo)`."""

    def __init__(self, d_model: int, bus_channels: int = BUS_CHANNELS) -> None:
        super().__init__()
        d_bus = max(16, d_model // 2)
        self.bus_in = nn.Linear(d_model, d_bus, bias=False)
        self.bus_prio_proj = nn.Linear(3, d_bus, bias=False)
        self.bus_gate = nn.Linear(d_model, bus_channels, bias=True)
        self.bus_out = nn.Linear(d_bus, d_model, bias=False)
        self.inv_scale = 1.0 / math.sqrt(NUM_ENTITY_TOKENS)

    def forward(
        self,
        core: torch.Tensor,            # [B, 32, d]
        ctx_tok: torch.Tensor,         # [B, 64, d]
        all_vocab_ids: torch.Tensor,   # [B, 96]
        all_present: torch.Tensor,     # [B, 96, 1]
        bus_prod_table: torch.Tensor,  # [V, K]
        bus_cons_table: torch.Tensor,  # [V, K]
        prio_feat: torch.Tensor,       # [96, 3]
    ) -> torch.Tensor:
        dtype = core.dtype
        v_max = bus_prod_table.shape[0] - 1
        core_ids = all_vocab_ids[:, :CORE_TOKENS].clamp(0, v_max)
        ctx_ids = all_vocab_ids[:, CORE_TOKENS:NUM_ENTITY_TOKENS].clamp(0, v_max)
        p_core = F.embedding(core_ids, bus_prod_table).to(dtype) * all_present[:, :CORE_TOKENS, :]
        p_ctx = F.embedding(ctx_ids, bus_prod_table).to(dtype) * all_present[:, CORE_TOKENS:, :]
        c_core = F.embedding(core_ids, bus_cons_table).to(dtype) * all_present[:, :CORE_TOKENS, :]

        h_core = rms_norm(core)
        h_ctx = rms_norm(ctx_tok)
        prio = self.bus_prio_proj(prio_feat.to(dtype=dtype, device=core.device)).unsqueeze(0)
        v_prod_core = self.bus_in(h_core) + prio[:, :CORE_TOKENS, :]
        v_prod_ctx = self.bus_in(h_ctx) + prio[:, CORE_TOKENS:, :]

        bus_state = (
            torch.bmm(p_core.transpose(1, 2), v_prod_core)
            + torch.bmm(p_ctx.transpose(1, 2), v_prod_ctx)
        ) * self.inv_scale
        gate = torch.sigmoid(self.bus_gate(h_core))
        bus_read = torch.bmm(c_core * gate, bus_state)
        return core + self.bus_out(bus_read)


class BlockAttnRes(nn.Module):
    """Kimi Block-Delta `AttnRes (G=4)` depth-wise attention over bounded block checkpoints."""

    def __init__(self, d_model: int, n_layers: int, groups: int = 4) -> None:
        super().__init__()
        if n_layers < 2:
            raise ValueError(f"BlockAttnRes requires n_layers >= 2, got {n_layers}")
        self.n_layers = n_layers
        self.groups = max(1, groups)
        self.group_size = max(1, n_layers // self.groups)
        self.depth_queries = nn.Parameter(torch.zeros((n_layers - 1, d_model)))
        self.out_query = nn.Parameter(torch.zeros((d_model,)))

    @staticmethod
    def aggregate(sources: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        if len(sources) == 1:
            return sources[0]
        v = torch.stack(sources, dim=0)  # [S, B, T, d]
        k = rms_norm(v)
        logits = torch.einsum("sbtd,d->sbt", k.float(), query.float())
        alpha = F.softmax(logits, dim=0).to(dtype=v.dtype)
        return (alpha.unsqueeze(-1) * v).sum(dim=0)


class R0DeckCompiler(nn.Module):
    """6-character `R0HyperNet` + lean `f_deck` (1-hop Deck Bus + `4x30` Cross-Attention)."""

    def __init__(
        self,
        d_out: int,
        d_m: int = R0_D_MODEL,
        n_heads: int = R0_N_HEADS,
        n_layers: int = R0_N_LAYERS,
        bus_channels: int = BUS_CHANNELS,
        use_relu_sq: bool = True,
        attn_backend: str = "hybrid",
    ) -> None:
        super().__init__()
        self.d_m = d_m
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, d_m // self.n_heads)
        self.attn_backend = attn_backend
        self.char_compiler = R0HyperNet(
            d_out=d_out,
            d_m=d_m,
            n_heads=n_heads,
            n_layers=n_layers,
            use_relu_sq=use_relu_sq,
            attn_backend=attn_backend,
        )

        # Lean f_deck over sorted starting 30 cards
        d_bus_r0 = 64
        self.deck_in_proj = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d_m, bias=False)
        self.deck_bus_in = nn.Linear(d_m, d_bus_r0, bias=False)
        self.deck_bus_gate = nn.Linear(d_m, bus_channels, bias=True)
        self.deck_bus_out = nn.Linear(d_bus_r0, d_m, bias=False)
        self.deck_bus_inv_scale = 1.0 / math.sqrt(MY_DECK_SLOTS)

        self.deck_queries = nn.Parameter(torch.randn((4, d_m)) * 0.02)
        self.deck_q_proj = nn.Linear(d_m, d_m, bias=False)
        self.deck_kv_proj = nn.Linear(d_m, d_m * 2, bias=False)
        self.deck_attn_gate = nn.Linear(d_m, self.n_heads, bias=False)
        self.deck_attn_o = nn.Linear(d_m, d_m, bias=False)
        self.deck_out_proj = nn.Linear(4 * d_m, d_out, bias=False)
        self.deck_matchup_proj = nn.Linear(d_out, d_out, bias=False)
        self.speed_proj = nn.Linear(d_out * 2, R0_SPEED_DIM, bias=True)

        nn.init.normal_(self.deck_out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.deck_matchup_proj.weight)

    def forward(
        self,
        char_id_vec: torch.Tensor,
        char_sem_vec: torch.Tensor,
        *,
        deck_id_vec: torch.Tensor | None,
        deck_sem_vec: torch.Tensor | None,
        deck_vocab_ids: torch.Tensor | None,
        deck_present: torch.Tensor | None,
        bus_prod_table: torch.Tensor,
        bus_cons_table: torch.Tensor,
    ) -> MatchupCacheV9:
        char_cache = self.char_compiler(char_id_vec, char_sem_vec)
        z_char = char_cache.z_char
        z_chars_matchup = char_cache.z_matchup
        bsz = z_char.shape[0]
        dtype = z_char.dtype

        if (
            deck_id_vec is not None
            and deck_sem_vec is not None
            and deck_vocab_ids is not None
            and deck_present is not None
        ):
            dp = deck_present.to(dtype=dtype)  # [B, 30, 1]
            has_deck = (dp.sum(dim=1) > 0.5).to(dtype=dtype)  # [B, 1]
            d_tok = F.silu(rms_norm(self.deck_in_proj(torch.cat((deck_id_vec, deck_sem_vec), dim=-1))))
            d_tok = d_tok * dp

            ids = deck_vocab_ids.clamp(0, bus_prod_table.shape[0] - 1)
            p_mat = F.embedding(ids, bus_prod_table).to(dtype) * dp
            c_mat = F.embedding(ids, bus_cons_table).to(dtype) * dp
            hd = rms_norm(d_tok)
            bus_state = torch.bmm(p_mat.transpose(1, 2), self.deck_bus_in(hd)) * self.deck_bus_inv_scale
            bus_read = torch.bmm(c_mat * torch.sigmoid(self.deck_bus_gate(hd)), bus_state)
            d_tok = (d_tok + self.deck_bus_out(bus_read)) * dp

            # 1x 4x30 Cross-Attention (bias-free SDPA with deck padding mask)
            q_seed = self.deck_queries.to(dtype).unsqueeze(0).expand(bsz, -1, -1)
            hq = rms_norm(q_seed)
            q = rms_norm(self.deck_q_proj(hq).view(bsz, 4, self.n_heads, self.head_dim)).transpose(1, 2)
            k_raw, v_raw = self.deck_kv_proj(rms_norm(d_tok)).chunk(2, dim=-1)
            k = rms_norm(k_raw.view(bsz, MY_DECK_SLOTS, self.n_heads, self.head_dim)).transpose(1, 2)
            v = v_raw.view(bsz, MY_DECK_SLOTS, self.n_heads, self.head_dim).transpose(1, 2)
            mask_scale = 1e4 if dtype == torch.float16 else 1e9
            # Avoid all-masked NaN rows by leaving slot 0 unmasked when has_deck == 0 (multiplied by has_deck below)
            valid_1d = dp.squeeze(-1) >= 0.5
            no_cards = ~valid_1d.any(dim=1, keepdim=True)
            safe_valid = valid_1d.clone()
            safe_valid[:, 0:1] = safe_valid[:, 0:1] | no_cards
            deck_bias = ((~safe_valid).to(dtype) * (-mask_scale)).view(bsz, 1, 1, MY_DECK_SLOTS)
            # Direct FP32-score matmul for tiny 4x30 avoids unaligned S_kv=30 on cutlass efficient_attention.
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + deck_bias.float()
            attn_w = F.softmax(scores, dim=-1).to(v.dtype)
            attn_out = torch.matmul(attn_w, v).transpose(1, 2)
            gate = torch.sigmoid(self.deck_attn_gate(hq)).unsqueeze(-1)
            pooled = self.deck_attn_o((attn_out * gate).reshape(bsz, 4, self.d_m)).reshape(bsz, 4 * self.d_m)
            z_deck = self.deck_out_proj(pooled) * has_deck
        else:
            z_deck = z_char.new_zeros((bsz, z_char.shape[-1]))

        z_matchup = z_chars_matchup + self.deck_matchup_proj(z_deck)
        z_speed = F.silu(self.speed_proj(torch.cat((z_matchup, z_deck), dim=-1)))
        return MatchupCacheV9(z_char=z_char, z_matchup=z_matchup, z_deck=z_deck, z_speed=z_speed)


class _PostRmsNorm(nn.Module):
    """Weighted RMSNorm used on residual branches when `use_peri_ln=True`."""

    def __init__(self, d: int, init_scale: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((d,), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x) * self.weight.to(x.dtype)


class HybridBlockV9(nn.Module):
    """Bias-free QK-Norm hybrid Transformer block (`cross`, `self`, `ReLU²`/`SwiGLU` FFN + ADT)."""

    def __init__(
        self,
        d: int,
        n_heads: int,
        use_relu_sq: bool,
        ffn_mult: int,
        has_cross: bool,
        has_self: bool,
        attn_backend: str,
        use_peri_ln: bool = False,
        peri_init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, d // self.n_heads)
        self.use_relu_sq = use_relu_sq
        self.has_cross = has_cross
        self.has_self = has_self
        self.attn_backend = attn_backend
        d_ff = d * ffn_mult if use_relu_sq else d * 2

        if has_cross:
            self.cross_q: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cross_gate: nn.Linear | None = nn.Linear(d, self.n_heads, bias=False)
            self.cross_o: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cross_post_norm: _PostRmsNorm | None = (
                _PostRmsNorm(d, peri_init_scale) if use_peri_ln else None
            )
        else:
            self.cross_q = None
            self.cross_gate = None
            self.cross_o = None
            self.cross_post_norm = None

        if has_self:
            self.qkv: nn.Linear | None = nn.Linear(d, d * 3, bias=False)
            self.self_gate: nn.Linear | None = nn.Linear(d, self.n_heads, bias=False)
            self.o_proj: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.self_post_norm: _PostRmsNorm | None = (
                _PostRmsNorm(d, peri_init_scale) if use_peri_ln else None
            )
        else:
            self.qkv = None
            self.self_gate = None
            self.o_proj = None
            self.self_post_norm = None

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
        self.ffn_post_norm: _PostRmsNorm | None = (
            _PostRmsNorm(d, peri_init_scale) if use_peri_ln else None
        )

    def forward(
        self,
        x: torch.Tensor,
        k_ctx: torch.Tensor | None,
        v_ctx: torch.Tensor | None,
        ctx_bias: torch.Tensor | None,
        return_kv: bool = False,
        ffn_mod: torch.Tensor | None = None,
        self_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq, d = x.shape

        if self.cross_q is not None and self.cross_gate is not None and self.cross_o is not None:
            assert k_ctx is not None and v_ctx is not None and ctx_bias is not None
            h_c = rms_norm(x)
            q_c = rms_norm(self.cross_q(h_c).view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            cross_out = _cross_attention(q_c, k_ctx, v_ctx, ctx_bias, self.attn_backend).transpose(1, 2)
            c_gate = torch.sigmoid(self.cross_gate(h_c)).unsqueeze(-1)
            c_upd = self.cross_o((cross_out * c_gate).reshape(bsz, seq, d))
            if self.cross_post_norm is not None:
                c_upd = self.cross_post_norm(c_upd)
            x = x + c_upd

        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.qkv is not None and self.self_gate is not None and self.o_proj is not None:
            h_s = rms_norm(x)
            q_raw, k_raw, v_raw = self.qkv(h_s).chunk(3, dim=-1)
            q = rms_norm(q_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            k = rms_norm(k_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            v = v_raw.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            if return_kv:
                kv_out = (k, v)
            if self_bias is None:
                self_out = _self_attention(q, k, v, self.attn_backend).transpose(1, 2)
            else:
                self_out = _cross_attention(q, k, v, self_bias, self.attn_backend).transpose(1, 2)
            s_gate = torch.sigmoid(self.self_gate(h_s)).unsqueeze(-1)
            s_upd = self.o_proj((self_out * s_gate).reshape(bsz, seq, d))
            if self.self_post_norm is not None:
                s_upd = self.self_post_norm(s_upd)
            x = x + s_upd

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
        if self.ffn_post_norm is not None:
            ff = self.ffn_post_norm(ff)
        return x + ff, kv_out


class RetaimNetV9(nn.Module):
    """`RetaimNetV9` (`v9-Base` / `v9-Deep`) with baked `GTS-IR-Net` semantics."""

    def __init__(self, cfg: RetaimNetV9Config, ir_data: GtsIrData | None = None) -> None:
        super().__init__()
        if cfg.n_layers < 1:
            raise ValueError(f"RetaimNetV9 requires n_layers >= 1, got {cfg.n_layers}")
        if cfg.d_model % max(1, cfg.n_heads) != 0:
            raise ValueError(f"d_model={cfg.d_model} must be divisible by n_heads={cfg.n_heads}")

        if cfg.schema_version not in (9, 10):
            raise ValueError(f"RetaimNetV9 schema_version must be 9 or 10, got {cfg.schema_version}")
        exp_priv = int(native.V10_PRIVILEGED_DIM) if cfg.schema_version == 10 else PRIVILEGED_DIM
        if cfg.privileged_dim != exp_priv:
            raise ValueError(
                f"RetaimNetV9 schema_version={cfg.schema_version} requires privileged_dim={exp_priv}, got {cfg.privileged_dim}"
            )
        if cfg.use_r0_deck_compiler and cfg.use_simple_deck_pool:
            raise ValueError(
                "RetaimNetV9 cannot enable both `use_r0_deck_compiler` and `use_simple_deck_pool`"
            )

        self.cfg = cfg
        self._id_emb_baked = False
        d = cfg.d_model
        n_heads = max(1, cfg.n_heads)
        d_pwin = max(1, d // 2)
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ptr_scale = 1.0 / math.sqrt(PTR_DIM)

        # Non-persistent engine LUT buffers
        use_v10_bus = cfg.use_v10_bus_tables or cfg.schema_version == 10
        dense_lut = torch.tensor(native.dense_to_vocab_lut(), dtype=torch.long)
        raw_sem = (
            native.static_sem_v10_table()
            if (use_v10_bus and hasattr(native, "static_sem_v10_table"))
            else (
                native.static_sem_v9_table()
                if hasattr(native, "static_sem_v9_table")
                else native.static_sem_table()
            )
        )
        static_sem = torch.tensor(raw_sem, dtype=torch.float32).view(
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
        self.register_buffer("bus96_prio_feat", _build_bus96_prio_feat(cfg.schema_version), persistent=False)

        if use_v10_bus and cfg.bus_channels == BUS_CHANNELS and hasattr(native, "gts_bus_v10_tables"):
            raw_prod, raw_cons = native.gts_bus_v10_tables()
            bus_prod = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            bus_cons = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
        elif cfg.bus_channels == BUS_CHANNELS and hasattr(native, "gts_bus_v9_tables"):
            raw_prod, raw_cons = native.gts_bus_v9_tables()
            bus_prod = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            bus_cons = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
        elif cfg.bus_channels == BUS_CHANNELS and hasattr(native, "gts_bus_tables"):
            raw_prod, raw_cons = native.gts_bus_tables()
            bus_prod = torch.tensor(raw_prod, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
            bus_cons = torch.tensor(raw_cons, dtype=torch.float32).view(VOCAB_SIZE, BUS_CHANNELS)
        else:
            bus_prod, bus_cons = _build_default_bus_tables(static_sem, cfg.bus_channels)
        self.register_buffer("bus_prod", bus_prod, persistent=False)
        self.register_buffer("bus_cons", bus_cons, persistent=False)

        # Baked semantic table exported strictly as `gts_sem.weight` (frozen, excluded from optimizer)
        self.gts_sem = nn.Embedding(VOCAB_SIZE, STATIC_SEM_DIM)
        self.gts_sem.weight.requires_grad_(False)
        with torch.no_grad():
            self.gts_sem.weight.copy_(static_sem)

        if cfg.use_gts_ir_net:
            self.gts_encoder: GtsIrNet | None = GtsIrNet(
                ir_data=ir_data,
                d_out=STATIC_SEM_DIM,
                vocab_size=VOCAB_SIZE,
            )
            self.refresh_baked_gts_sem_()
        else:
            self.gts_encoder = None

        # Learned token ID embeddings (Radial Soft-Cap applied on lookup until baked)
        self.id_emb = nn.Embedding(cfg.vocab_size, EMB_DIM)
        self.equip_slot_emb = nn.Embedding(4, EMB_DIM)
        nn.init.normal_(self.id_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()

        if cfg.use_sheaf_equip:
            self.sheaf_equip: SheafEquipRestriction | None = SheafEquipRestriction(
                d, EMB_DIM + STATIC_SEM_DIM
            )
            self.char_equip_fc: nn.Linear | None = None
        else:
            self.sheaf_equip = None
            self.char_equip_fc = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=False)
        self.full_bus96: FullBus96Pass | None = (
            FullBus96Pass(d, cfg.bus_channels) if cfg.use_full_bus96 else None
        )
        self.r0_compiler: R0DeckCompiler | None = (
            R0DeckCompiler(
                d_out=d,
                d_m=cfg.r0_d_model,
                n_heads=cfg.r0_n_heads,
                n_layers=cfg.r0_n_layers,
                bus_channels=cfg.bus_channels,
                use_relu_sq=cfg.use_relu_sq,
                attn_backend=cfg.attn_backend,
            )
            if cfg.use_r0_deck_compiler
            else None
        )
        if cfg.use_simple_deck_pool:
            self.deck_simple_fc: nn.Linear | None = nn.Linear(
                EMB_DIM + STATIC_SEM_DIM, d, bias=False
            )
            nn.init.normal_(self.deck_simple_fc.weight, mean=0.0, std=0.02)
        else:
            self.deck_simple_fc = None

        self.global_fc = nn.Linear(GLOBAL_FEAT_DIM, d, bias=True)
        self.token_fc = nn.Linear(TOKEN_IN_DIM, d, bias=False)
        self.core_pos_emb = nn.Embedding(CORE_TOKENS, d)
        self.ctx_pos_emb = nn.Embedding(CONTEXT_TOKENS, d)
        self.cross_kv: nn.Linear | None = (
            None if cfg.use_isotropic_96 else nn.Linear(d, d * 2, bias=False)
        )
        nn.init.normal_(self.core_pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.ctx_pos_emb.weight, mean=0.0, std=0.02)

        # GEMM-fused ADT([cls, z_speed])
        if cfg.use_adt_modes:
            self.adt_mode_router: nn.Linear | None = nn.Linear(d + R0_SPEED_DIM, cfg.adt_num_modes, bias=True)
            self.adt_mod_fused: nn.Linear | None = nn.Linear(cfg.adt_num_modes, cfg.n_layers * d, bias=False)
            nn.init.normal_(self.adt_mod_fused.weight, mean=0.0, std=0.02)
        else:
            self.adt_mode_router = None
            self.adt_mod_fused = None

        self.block_attnres: BlockAttnRes | None = (
            BlockAttnRes(d, cfg.n_layers, cfg.attnres_groups)
            if (cfg.use_block_attnres and cfg.n_layers >= 2)
            else None
        )

        block_sched = [
            (False, True) if cfg.use_isotropic_96 else layer_schedule_v9(i, cfg.n_layers)
            for i in range(cfg.n_layers)
        ]
        n_sub = sum(int(hc) + int(hs) + 1 for hc, hs in block_sched)
        peri_init_scale = 1.0 / math.sqrt(max(1, n_sub))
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
                    peri_init_scale=peri_init_scale,
                )
                for i in range(cfg.n_layers)
            ]
        )

        if cfg.use_isotropic_96:
            self.ptr_ctx_q: nn.Linear | None = None
            self.ptr_ctx_gate: nn.Linear | None = None
            self.ptr_ctx_o: nn.Linear | None = None
        else:
            self.ptr_ctx_q = nn.Linear(d, d, bias=False)
            self.ptr_ctx_gate = nn.Linear(d, n_heads, bias=False)
            self.ptr_ctx_o = nn.Linear(d, d, bias=False)
        self.ctx_fc = nn.Linear(d * 3, d, bias=True)

        self.actor_h3 = nn.ModuleList([ResReLuSqBlock(d, d * 2) for _ in range(cfg.actor_h3_blocks)])
        self.critic_h3 = nn.ModuleList([ResReLuSqBlock(d, d * 2) for _ in range(cfg.critic_h3_blocks)])

        # Served policy pointers (122 actions)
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

        # Served value & belief heads
        self.pwin_fc1 = nn.Linear(d, d_pwin, bias=True)
        self.pwin_fc2 = nn.Linear(d_pwin, 1, bias=True)
        self.belief_fc1 = nn.Linear(d, d, bias=True)
        self.belief_fc2 = nn.Linear(d, cfg.privileged_dim, bias=True)
        static_in_dim = d if cfg.use_r0_deck_compiler else (EMB_DIM + STATIC_SEM_DIM) * 2
        self.belief_static_fc1 = nn.Linear(static_in_dim, 64, bias=True)
        self.belief_static_fc2 = nn.Linear(64, cfg.privileged_dim, bias=True)

        # Critic & training-only heads (pruned pmp_lambda, hji_cbf, v_jump!)
        self.critic_fc1 = nn.Linear(d + cfg.privileged_dim, d, bias=True)
        self.critic_hl = nn.Linear(d, HL_NUM_BINS, bias=True)
        self.critic_win = nn.Linear(d, 1, bias=True)
        self.critic_win_iaac = nn.Linear(d, 1, bias=True)
        with torch.no_grad():
            self.critic_win_iaac.weight.copy_(self.critic_win.weight)
            self.critic_win_iaac.bias.copy_(self.critic_win.bias)
        if cfg.use_critic_opp_hand:
            self.critic_opp_hand_fc: nn.Linear | None = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=True)
            self.critic_opp_hand_proj: nn.Linear | None = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.critic_opp_hand_proj.weight)
            nn.init.zeros_(self.critic_opp_hand_proj.bias)
        else:
            self.critic_opp_hand_fc = None
            self.critic_opp_hand_proj = None

        self.aux_eor_hp = nn.Linear(d, 1, bias=True)
        self.aux_eor_ko = nn.Linear(d, 2, bias=True)
        self.aux_char_surv = nn.Linear(d, 1, bias=True)
        self.nrs_head = nn.Linear(d, NRS_AUX_DIM, bias=True)
        if cfg.use_r0_deck_compiler:
            self.r0_speed_head: nn.Linear | None = nn.Linear(R0_SPEED_DIM, 1, bias=True)
            self.r0_first_ko_head: nn.Linear | None = nn.Linear(d, 3, bias=True)
            self.r0_duel_oracle_head: nn.Linear | None = nn.Linear(d, 1, bias=True)
        else:
            self.r0_speed_head = None
            self.r0_first_ko_head = None
            self.r0_duel_oracle_head = None

    @torch.no_grad()
    def refresh_baked_gts_sem_(self) -> None:
        """Re-bake `self.gts_sem.weight` from `self.gts_encoder` in FP32 eval mode."""
        if self.gts_encoder is None:
            return
        was_training = self.gts_encoder.training
        self.gts_encoder.eval()
        baked = self.gts_encoder(self.static_sem, ir_slot_dropout=0.0, return_hidden=False)
        assert isinstance(baked, torch.Tensor)
        self.gts_sem.weight.copy_(baked.to(device=self.gts_sem.weight.device, dtype=torch.float32))
        if was_training:
            self.gts_encoder.train()

    def remap_dense_ids(self, dense_ids: torch.Tensor) -> torch.Tensor:
        clamped = dense_ids.long().clamp(0, native.DENSE_VOCAB_SIZE - 1)
        return F.embedding(clamped, self.dense_to_vocab.unsqueeze(1)).squeeze(-1)

    def _embed_ids(self, mapped_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        ids = mapped_ids.clamp(0, self.cfg.vocab_size - 1)
        emb = self.id_emb(ids)
        if not self._id_emb_baked and self.cfg.id_soft_cap_radius > 0.0:
            emb = radial_soft_cap(emb, self.cfg.id_soft_cap_radius)
        return emb.to(target_dtype) if emb.dtype != target_dtype else emb

    def _active_sem_table(
        self,
        *,
        use_live_encoder: bool,
        ir_slot_dropout: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.training and self.gts_encoder is not None and use_live_encoder:
            sem_full, h_ir = self.gts_encoder(
                self.static_sem,
                ir_slot_dropout=ir_slot_dropout,
                return_hidden=True,
            )
            return sem_full, h_ir
        return self.gts_sem.weight, None

    def _lookup_sem(
        self,
        mapped_ids: torch.Tensor,
        sem_table: torch.Tensor,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        ids = mapped_ids.clamp(0, sem_table.shape[0] - 1)
        sem = F.embedding(ids, sem_table)
        return sem.to(target_dtype) if sem.dtype != target_dtype else sem

    def _make_drop_salt(
        self,
        drop_seed: int | torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(drop_seed, torch.Tensor):
            return drop_seed
        if drop_seed is not None:
            return torch.tensor(int(drop_seed) & 0xFFFF, device=device, dtype=torch.int64)
        return torch.randint(0, 65536, (), device=device, dtype=torch.int64)

    def _pool_simple_deck(
        self,
        deck_v: torch.Tensor | None,
        sem_table: torch.Tensor,
        w_dtype: torch.dtype,
        *,
        bsz: int,
        device: torch.device,
        do_ppg_drop: bool = False,
        salt: torch.Tensor | int = 0,
        ppg_id_dropout: float = 0.0,
        apply_deck_dropout: bool = False,
    ) -> torch.Tensor:
        if self.deck_simple_fc is None or deck_v is None:
            return torch.zeros((bsz, self.cfg.d_model), device=device, dtype=w_dtype)
        d_id = self._embed_ids(deck_v, w_dtype)
        if do_ppg_drop and ppg_id_dropout > 0.0:
            d_keep = _hash_id_keep(deck_v, salt, ppg_id_dropout).to(w_dtype).unsqueeze(-1)
            d_id = d_id * d_keep
        d_sem = self._lookup_sem(deck_v, sem_table, w_dtype)
        d_pres = (deck_v > 0).to(w_dtype).unsqueeze(-1)
        if self.training and apply_deck_dropout and self.cfg.deck_dropout > 0.0:
            row_keep = (
                torch.rand((bsz, 1, 1), device=deck_v.device) >= self.cfg.deck_dropout
            ).to(w_dtype)
            d_pres = d_pres * row_keep
        has_deck = (d_pres.sum(dim=1) > 0.5).to(w_dtype)  # [B, 1]
        d_cat = torch.cat((d_id, d_sem), dim=-1) * d_pres
        d_mean = d_cat.sum(dim=1) / d_pres.sum(dim=1).clamp_min(1.0)
        return self.deck_simple_fc(d_mean) * has_deck

    def compile_matchup(
        self,
        char_vocab_ids: torch.Tensor,
        my_deck_vocab_ids: torch.Tensor | None = None,
        *,
        use_live_encoder: bool = False,
        ir_slot_dropout: float = 0.0,
        allow_empty_deck: bool = False,
    ) -> MatchupCacheV9:
        bsz = char_vocab_ids.shape[0]
        w_dtype = _compute_dtype(self.token_fc.weight, self.token_fc.weight)
        d = self.cfg.d_model
        if self.r0_compiler is None:
            if self.deck_simple_fc is not None:
                if my_deck_vocab_ids is None and not allow_empty_deck:
                    raise ValueError(
                        "RetaimNetV9.compile_matchup requires `my_deck_vocab_ids` when `use_simple_deck_pool` is enabled "
                        "(pass `allow_empty_deck=True` to explicitly run without deck context)"
                    )
                sem_table, _ = self._active_sem_table(
                    use_live_encoder=use_live_encoder, ir_slot_dropout=ir_slot_dropout
                )
                z_deck = self._pool_simple_deck(
                    my_deck_vocab_ids,
                    sem_table,
                    w_dtype,
                    bsz=bsz,
                    device=char_vocab_ids.device,
                )
            else:
                z_deck = torch.zeros((bsz, d), device=char_vocab_ids.device, dtype=w_dtype)
            return MatchupCacheV9(
                z_char=torch.zeros((bsz, TOTAL_CHARS_LEN, d), device=char_vocab_ids.device, dtype=w_dtype),
                z_matchup=torch.zeros((bsz, d), device=char_vocab_ids.device, dtype=w_dtype),
                z_deck=z_deck,
                z_speed=torch.zeros((bsz, R0_SPEED_DIM), device=char_vocab_ids.device, dtype=w_dtype),
            )
        if my_deck_vocab_ids is None and not allow_empty_deck:
            raise ValueError(
                "RetaimNetV9.compile_matchup requires `my_deck_vocab_ids` when `r0_compiler` is enabled "
                "(pass `allow_empty_deck=True` to explicitly run without deck context)"
            )
        sem_table, _ = self._active_sem_table(
            use_live_encoder=use_live_encoder, ir_slot_dropout=ir_slot_dropout
        )
        char_id_vec = self._embed_ids(char_vocab_ids, w_dtype)
        char_sem_vec = self._lookup_sem(char_vocab_ids, sem_table, w_dtype)
        if my_deck_vocab_ids is not None:
            deck_id_vec = self._embed_ids(my_deck_vocab_ids, w_dtype)
            deck_sem_vec = self._lookup_sem(my_deck_vocab_ids, sem_table, w_dtype)
            deck_present = (my_deck_vocab_ids > 0).to(w_dtype).unsqueeze(-1)
        else:
            deck_id_vec = None
            deck_sem_vec = None
            deck_present = None
        return self.r0_compiler(
            char_id_vec,
            char_sem_vec,
            deck_id_vec=deck_id_vec,
            deck_sem_vec=deck_sem_vec,
            deck_vocab_ids=my_deck_vocab_ids,
            deck_present=deck_present,
            bus_prod_table=self.bus_prod,
            bus_cons_table=self.bus_cons,
        )

    def compile_matchup_from_dense(
        self,
        char_dense_ids: torch.Tensor,
        my_deck_dense_ids: torch.Tensor | None = None,
        *,
        allow_empty_deck: bool = False,
    ) -> MatchupCacheV9:
        deck_v = self.remap_dense_ids(my_deck_dense_ids) if my_deck_dense_ids is not None else None
        return self.compile_matchup(
            self.remap_dense_ids(char_dense_ids), deck_v, allow_empty_deck=allow_empty_deck
        )

    def _compute_belief_static(
        self,
        char_vocab_ids: torch.Tensor,
        z_matchup: torch.Tensor | None,
        sem_table: torch.Tensor,
        w_dtype: torch.dtype,
    ) -> torch.Tensor:
        if z_matchup is not None and self.r0_compiler is not None:
            static_in = z_matchup.to(w_dtype) if z_matchup.dtype != w_dtype else z_matchup
        else:
            id_c = self._embed_ids(char_vocab_ids, w_dtype)
            sem_c = self._lookup_sem(char_vocab_ids, sem_table, w_dtype)
            c_cat = torch.cat((id_c, sem_c), dim=-1)
            static_in = torch.cat((c_cat[:, :MY_CHARS_LEN].mean(dim=1), c_cat[:, MY_CHARS_LEN:].mean(dim=1)), dim=-1)
        h = F.silu(rms_norm(self.belief_static_fc1(static_in)))
        return self.belief_static_fc2(h).float()

    def encode_backbone(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        need_policy_tensors: bool,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        use_live_encoder: bool = False,
        ir_slot_dropout: float = 0.0,
        ppg_id_dropout: float = 0.0,
        ppg_char_id_dropout: float = 0.0,
        apply_deck_dropout: bool = False,
        drop_seed: int | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        bsz = actor_obs.shape[0]
        w_dtype = _compute_dtype(actor_obs, self.token_fc.weight)
        obs = actor_obs.to(w_dtype) if actor_obs.dtype != w_dtype else actor_obs

        sem_table, ir_hidden = self._active_sem_table(
            use_live_encoder=use_live_encoder,
            ir_slot_dropout=ir_slot_dropout,
        )

        eq_present_4d = (char_equip_ids > 0).to(w_dtype).view(bsz, TOTAL_CHARS_LEN, 4, 1)
        raw_ids_all = torch.cat((token_ids, char_equip_ids), dim=1)  # [B, 120]
        raw_mapped_all = self.remap_dense_ids(raw_ids_all)
        char_vocab_ids = raw_mapped_all[:, :TOTAL_CHARS_LEN]
        tok_vocab_ids = raw_mapped_all[:, :NUM_ENTITY_TOKENS]
        eq_vocab_ids = raw_mapped_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS]

        do_ppg_drop = self.training and (ppg_id_dropout > 0.0 or ppg_char_id_dropout > 0.0)
        salt: torch.Tensor | int = (
            self._make_drop_salt(drop_seed, raw_mapped_all.device) if do_ppg_drop else 0
        )

        g_feat = obs[:, :GLOBAL_FEAT_DIM]
        t_feat = obs[:, GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM].view(
            bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM
        )
        core_live = (t_feat[:, :REGISTER_TOK_IDX, 0:1] >= 0.5).to(w_dtype)
        all_present = (t_feat[:, :, 0:1] >= 0.5).to(w_dtype)
        ctx_present = t_feat[:, CORE_TOKENS:NUM_ENTITY_TOKENS, 0]
        mask_scale = 1e4 if w_dtype == torch.float16 else 1e9
        ctx_bias = ((ctx_present < 0.5).to(w_dtype) * (-mask_scale)).view(bsz, 1, 1, CONTEXT_TOKENS).contiguous()

        hand_bank_oh = (
            t_feat[
                :, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, HAND_BANK_FEAT_START:HAND_BANK_FEAT_END
            ]
            if need_policy_tensors
            else None
        )
        g_proj = F.silu(rms_norm(self.global_fc(g_feat)))

        emb_all = self._embed_ids(raw_mapped_all, w_dtype)
        sem_all = self._lookup_sem(raw_mapped_all, sem_table, w_dtype)
        id_vec = emb_all[:, :NUM_ENTITY_TOKENS, :]
        sem_vec = sem_all[:, :NUM_ENTITY_TOKENS, :]
        eq_vec = emb_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :]
        eq_sem = sem_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :]

        if do_ppg_drop:
            char_keep = _hash_id_keep(char_vocab_ids, salt, ppg_char_id_dropout).to(w_dtype).unsqueeze(-1)
            nonchar_keep = _hash_id_keep(tok_vocab_ids[:, TOTAL_CHARS_LEN:], salt, ppg_id_dropout).to(w_dtype).unsqueeze(-1)
            id_vec = torch.cat((id_vec[:, :TOTAL_CHARS_LEN] * char_keep, id_vec[:, TOTAL_CHARS_LEN:] * nonchar_keep), dim=1)
            eq_keep = _hash_id_keep(eq_vocab_ids, salt, ppg_id_dropout).to(w_dtype).unsqueeze(-1)
            eq_vec = eq_vec * eq_keep

        t_in = torch.cat((t_feat, id_vec, sem_vec), dim=2)
        e_tok_raw = F.silu(rms_norm(self.token_fc(t_in)))

        eq_vec_4d = eq_vec.view(bsz, TOTAL_CHARS_LEN, 4, EMB_DIM)
        eq_sem_4d = eq_sem.view(bsz, TOTAL_CHARS_LEN, 4, STATIC_SEM_DIM)
        slot_vec = self.equip_slot_emb.weight.to(w_dtype).view(1, 1, 4, EMB_DIM)
        if self.sheaf_equip is not None:
            chars_fused = self.sheaf_equip(
                e_tok_raw[:, :TOTAL_CHARS_LEN, :],
                torch.cat((eq_vec_4d + slot_vec, eq_sem_4d), dim=-1),
                eq_present_4d,
            )
        else:
            assert self.char_equip_fc is not None
            eq_cat = torch.cat((eq_vec_4d + slot_vec, eq_sem_4d), dim=-1) * eq_present_4d
            eq_mean = eq_cat.sum(dim=2) / eq_present_4d.sum(dim=2).clamp_min(1.0)
            chars_fused = e_tok_raw[:, :TOTAL_CHARS_LEN, :] + self.char_equip_fc(eq_mean)

        core = torch.cat((chars_fused, e_tok_raw[:, TOTAL_CHARS_LEN:CORE_TOKENS, :]), dim=1)
        core = core + self.core_pos_emb.weight.to(w_dtype).unsqueeze(0) + g_proj.unsqueeze(1)
        ctx_tok = e_tok_raw[:, CORE_TOKENS:NUM_ENTITY_TOKENS, :] + self.ctx_pos_emb.weight.to(w_dtype).unsqueeze(0)

        # R0-DeckCompiler (`z_char -> [0..6]`, `z_deck -> [30]`, `z_matchup -> [31]`)
        if self.r0_compiler is not None:
            if matchup_cache is not None:
                z_char, z_matchup, z_deck, z_speed = matchup_cache
                if z_char.dtype != w_dtype:
                    z_char = z_char.to(w_dtype)
                if z_matchup.dtype != w_dtype:
                    z_matchup = z_matchup.to(w_dtype)
                if z_deck.dtype != w_dtype:
                    z_deck = z_deck.to(w_dtype)
                if z_speed.dtype != w_dtype:
                    z_speed = z_speed.to(w_dtype)
                if z_char.shape[0] == 1 and bsz > 1:
                    z_char = z_char.expand(bsz, -1, -1)
                    z_matchup = z_matchup.expand(bsz, -1)
                    z_deck = z_deck.expand(bsz, -1)
                    z_speed = z_speed.expand(bsz, -1)
            else:
                if my_deck_ids is None and not allow_empty_deck:
                    raise ValueError(
                        "RetaimNetV9 requires `my_deck_ids` or `matchup_cache` when `r0_compiler` is enabled "
                        "(pass `allow_empty_deck=True` to explicitly run without deck context)"
                    )
                deck_v = self.remap_dense_ids(my_deck_ids) if my_deck_ids is not None else None
                if deck_v is not None:
                    d_id = self._embed_ids(deck_v, w_dtype)
                    if do_ppg_drop and ppg_id_dropout > 0.0:
                        d_keep = _hash_id_keep(deck_v, salt, ppg_id_dropout).to(w_dtype).unsqueeze(-1)
                        d_id = d_id * d_keep
                    d_sem = self._lookup_sem(deck_v, sem_table, w_dtype)
                    d_pres = (deck_v > 0).to(w_dtype).unsqueeze(-1)
                    if self.training and apply_deck_dropout and self.cfg.deck_dropout > 0.0:
                        row_keep = (
                            torch.rand((bsz, 1, 1), device=deck_v.device) >= self.cfg.deck_dropout
                        ).to(w_dtype)
                        d_pres = d_pres * row_keep
                else:
                    d_id = None
                    d_sem = None
                    d_pres = None
                rc = self.r0_compiler(
                    id_vec[:, :TOTAL_CHARS_LEN],
                    sem_vec[:, :TOTAL_CHARS_LEN],
                    deck_id_vec=d_id,
                    deck_sem_vec=d_sem,
                    deck_vocab_ids=deck_v,
                    deck_present=d_pres,
                    bus_prod_table=self.bus_prod,
                    bus_cons_table=self.bus_cons,
                )
                z_char, z_matchup, z_deck, z_speed = rc.z_char, rc.z_matchup, rc.z_deck, rc.z_speed

            core = torch.cat(
                (
                    core[:, :TOTAL_CHARS_LEN] + z_char,
                    core[:, TOTAL_CHARS_LEN:MY_DECK_TOK_IDX],
                    core[:, MY_DECK_TOK_IDX : MY_DECK_TOK_IDX + 1] + z_deck.unsqueeze(1),
                    core[:, REGISTER_TOK_IDX : REGISTER_TOK_IDX + 1] + z_matchup.unsqueeze(1),
                ),
                dim=1,
            )
        else:
            if self.deck_simple_fc is not None:
                if matchup_cache is not None:
                    z_deck = matchup_cache.z_deck
                    if z_deck.dtype != w_dtype:
                        z_deck = z_deck.to(w_dtype)
                    if z_deck.shape[0] == 1 and bsz > 1:
                        z_deck = z_deck.expand(bsz, -1)
                else:
                    if my_deck_ids is None and not allow_empty_deck:
                        raise ValueError(
                            "RetaimNetV9 requires `my_deck_ids` or `matchup_cache` when `use_simple_deck_pool` is enabled "
                            "(pass `allow_empty_deck=True` to explicitly run without deck context)"
                        )
                    deck_v = self.remap_dense_ids(my_deck_ids) if my_deck_ids is not None else None
                    z_deck = self._pool_simple_deck(
                        deck_v,
                        sem_table,
                        w_dtype,
                        bsz=bsz,
                        device=core.device,
                        do_ppg_drop=do_ppg_drop,
                        salt=salt,
                        ppg_id_dropout=ppg_id_dropout,
                        apply_deck_dropout=apply_deck_dropout,
                    )
                core = torch.cat(
                    (
                        core[:, :MY_DECK_TOK_IDX],
                        core[:, MY_DECK_TOK_IDX : MY_DECK_TOK_IDX + 1] + z_deck.unsqueeze(1),
                        core[:, REGISTER_TOK_IDX : REGISTER_TOK_IDX + 1],
                    ),
                    dim=1,
                )
            z_matchup = core.new_zeros((bsz, self.cfg.d_model))
            z_speed = core.new_zeros((bsz, R0_SPEED_DIM))

        # Full 96 -> 32-ch -> Core 32 Bus Incidence Pass
        if self.full_bus96 is not None:
            core = self.full_bus96(
                core,
                ctx_tok,
                tok_vocab_ids,
                all_present,
                self.bus_prod,
                self.bus_cons,
                self.bus96_prio_feat,
            )

        # GEMM-fused ADT([cls, z_speed])
        mode_probs: torch.Tensor | None = None
        ffn_mods: torch.Tensor | None = None
        if self.adt_mode_router is not None and self.adt_mod_fused is not None:
            adt_in = torch.cat((rms_norm(core[:, GLOBAL_CLS_TOK_IDX, :]), z_speed), dim=-1)
            mode_logits = self.adt_mode_router(adt_in).float()
            mode_probs = F.softmax(mode_logits, dim=-1)
            ffn_mods = (1.0 + 0.5 * torch.tanh(self.adt_mod_fused(mode_probs.to(w_dtype)))).view(
                bsz, len(self.blocks), self.cfg.d_model
            )

        if self.cfg.use_peri_ln:
            core = rms_norm(core)
            ctx_tok = rms_norm(ctx_tok)

        n_blocks = len(self.blocks)
        if self.cfg.use_isotropic_96:
            x_all = torch.cat((core, ctx_tok), dim=1)
            all_bias = torch.cat(
                (ctx_bias.new_zeros((bsz, 1, 1, CORE_TOKENS)), ctx_bias),
                dim=-1,
            ).contiguous()
            if self.block_attnres is not None:
                ar = self.block_attnres
                completed = [x_all]
                cur: torch.Tensor | None = None
                for i, blk in enumerate(self.blocks):
                    if i == 0:
                        h_in = x_all
                    else:
                        if i % ar.group_size == 0 and cur is not None:
                            completed.append(cur)
                            cur = None
                        sources = completed if cur is None else [*completed, cur]
                        h_in = ar.aggregate(sources, ar.depth_queries[i - 1])
                    h_out, _ = blk(
                        h_in,
                        None,
                        None,
                        None,
                        return_kv=False,
                        ffn_mod=(ffn_mods[:, i, :] if ffn_mods is not None else None),
                        self_bias=all_bias,
                    )
                    cur = h_out
                final_sources = completed if cur is None else [*completed, cur]
                x_all = ar.aggregate(final_sources, ar.out_query)
            else:
                for i, blk in enumerate(self.blocks):
                    x_all, _ = blk(
                        x_all,
                        None,
                        None,
                        None,
                        return_kv=False,
                        ffn_mod=(ffn_mods[:, i, :] if ffn_mods is not None else None),
                        self_bias=all_bias,
                    )
            core = x_all[:, :CORE_TOKENS, :]
            ptr_ctx: torch.Tensor | None = (
                x_all[:, CORE_TOKENS : CORE_TOKENS + PTR_CTX_LEN, :] if need_policy_tensors else None
            )
        else:
            # Shared Context 64 K/V
            assert self.cross_kv is not None
            kc_raw, vc_raw = self.cross_kv(rms_norm(ctx_tok)).chunk(2, dim=-1)
            k_ctx = rms_norm(kc_raw.view(bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim)).transpose(1, 2)
            v_ctx = vc_raw.view(bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim).transpose(1, 2)

            last_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None
            if self.block_attnres is not None:
                ar = self.block_attnres
                completed = [core]
                cur = None
                for i, blk in enumerate(self.blocks):
                    if i == 0:
                        h_in = core
                    else:
                        if i % ar.group_size == 0 and cur is not None:
                            completed.append(cur)
                            cur = None
                        sources = completed if cur is None else [*completed, cur]
                        h_in = ar.aggregate(sources, ar.depth_queries[i - 1])
                    h_out, kv_opt = blk(
                        h_in,
                        k_ctx,
                        v_ctx,
                        ctx_bias,
                        return_kv=(need_policy_tensors and i + 1 == n_blocks),
                        ffn_mod=(ffn_mods[:, i, :] if ffn_mods is not None else None),
                    )
                    cur = h_out
                    if kv_opt is not None:
                        last_self_kv = kv_opt
                final_sources = completed if cur is None else [*completed, cur]
                core = ar.aggregate(final_sources, ar.out_query)
            else:
                for i, blk in enumerate(self.blocks):
                    core, kv_opt = blk(
                        core,
                        k_ctx,
                        v_ctx,
                        ctx_bias,
                        return_kv=(need_policy_tensors and i + 1 == n_blocks),
                        ffn_mod=(ffn_mods[:, i, :] if ffn_mods is not None else None),
                    )
                    if kv_opt is not None:
                        last_self_kv = kv_opt

            ptr_ctx = None
            if need_policy_tensors:
                assert last_self_kv is not None
                assert (
                    self.ptr_ctx_q is not None
                    and self.ptr_ctx_gate is not None
                    and self.ptr_ctx_o is not None
                )
                k_last, v_last = last_self_kv
                d = core.shape[-1]
                ptr_ctx_raw = ctx_tok[:, :PTR_CTX_LEN, :]
                h_p = rms_norm(ptr_ctx_raw)
                q_p = rms_norm(self.ptr_ctx_q(h_p).view(bsz, PTR_CTX_LEN, self.n_heads, self.head_dim)).transpose(1, 2)
                p_out = _self_attention(q_p, k_last, v_last, self.cfg.attn_backend).transpose(1, 2)
                p_gate = torch.sigmoid(self.ptr_ctx_gate(h_p)).unsqueeze(-1)
                ptr_ctx = ptr_ctx_raw + self.ptr_ctx_o((p_out * p_gate).reshape(bsz, PTR_CTX_LEN, d))

        cls_tok = core[:, GLOBAL_CLS_TOK_IDX, :]
        core_mean = (core[:, :REGISTER_TOK_IDX, :] * core_live).sum(dim=1) / core_live.sum(dim=1).clamp_min(1.0)
        ctx = F.silu(rms_norm(self.ctx_fc(torch.cat((cls_tok, core_mean, g_proj), dim=1))))

        if need_policy_tensors:
            return ctx, core, ptr_ctx, hand_bank_oh, mode_probs, z_matchup, z_speed, char_vocab_ids, sem_table, ir_hidden
        return ctx, None, None, None, mode_probs, z_matchup, z_speed, char_vocab_ids, sem_table, ir_hidden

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

        sw_logits = self.ptr_switch(my_chars).squeeze(-1)
        skill_all = self.ptr_skill(active_skills).squeeze(-1)
        skill_logits = skill_all[:, :INNATE_SKILLS_LEN]
        tech_logit = skill_all[:, INNATE_SKILLS_LEN:]

        hand_scalars = self.ptr_hand_scalars(my_hands)
        play_notarget = hand_scalars[:, :, 0:1]
        tune_logits = hand_scalars[:, :, 1]

        q_card = self.ptr_card_q(my_hands)
        zeros_1 = torch.zeros((bsz, 1, PTR_DIM), device=q_card.device, dtype=q_card.dtype)
        k_all = torch.cat(
            (
                torch.cat((self.ptr_my_char_k(my_chars), zeros_1), dim=1),
                torch.cat((self.ptr_opp_char_k(opp_chars), zeros_1), dim=1),
                self.ptr_my_supp_k(my_supports),
                self.ptr_my_summ_k(my_summons),
                self.ptr_opp_summ_k(opp_summons),
            ),
            dim=1,
        )
        s_all = (torch.bmm(q_card, k_all.transpose(1, 2)) * self.ptr_scale).view(bsz, MY_HANDS_LEN, 5, 4)
        hb = hand_bank_oh.to(w_dtype) if hand_bank_oh.dtype != w_dtype else hand_bank_oh
        play_logits = torch.cat((play_notarget, (s_all * hb.unsqueeze(-1)).sum(dim=2)), dim=2).reshape(
            bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD
        )

        head_meta = self.head_meta(ctx_h3)
        declare_end_logit = head_meta[:, 0:1]
        mull_w = self.ptr_mulligan(my_hands[:, :MULLIGAN_HAND_LEN, :]).squeeze(-1)
        mulligan_logits = mull_w @ self.mulligan_bits.to(mull_w.dtype) + head_meta[:, 1:2]
        reroll_logits = head_meta[:, 2:18]
        sel_q = self.ptr_select_q(ctx_h3).unsqueeze(1)
        sel_k = self.ptr_select_k(select_cands)
        select_logits = (torch.bmm(sel_q, sel_k.transpose(1, 2)) * self.ptr_scale).squeeze(1) + head_meta[:, 18:23]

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
        return F.log_softmax(logits + (action_mask.float() - 1.0) * 1e9, dim=1)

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
        sem_table: torch.Tensor,
        *,
        ppg_id_dropout: float = 0.0,
        drop_seed: int | torch.Tensor | None = None,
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
        if self.training and ppg_id_dropout > 0.0:
            salt = self._make_drop_salt(drop_seed, mapped.device)
            id_vec = id_vec * _hash_id_keep(mapped, salt, ppg_id_dropout).to(v_h.dtype).unsqueeze(-1)
        oh_emb = torch.cat((id_vec, self._lookup_sem(mapped, sem_table, v_h.dtype)), dim=-1)
        oh_pool = (oh_emb * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        has_any = (valid.sum(dim=1) > 0.5).to(v_h.dtype)
        return v_h + has_any * self.critic_opp_hand_proj(F.silu(rms_norm(self.critic_opp_hand_fc(oh_pool))))

    def _hl_expected_scalar(self, v_oracle_logits_f32: torch.Tensor) -> torch.Tensor:
        return (F.softmax(v_oracle_logits_f32, dim=1) * self.hl_bin_centers.unsqueeze(0)).sum(dim=1)

    def _pwin_logit(self, ctx_h3: torch.Tensor) -> torch.Tensor:
        return self.pwin_fc2(F.silu(rms_norm(self.pwin_fc1(ctx_h3)))).squeeze(-1).float()

    def _belief(self, ctx_h3: torch.Tensor) -> torch.Tensor:
        return self.belief_fc2(F.silu(rms_norm(self.belief_fc1(ctx_h3)))).float()

    @torch.no_grad()
    def measure_trunk_rms(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        allow_empty_deck: bool = False,
    ) -> float:
        """Compute unnormalized activation RMS of post-block `core` residual tokens."""
        _, core, *_ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None
        return float(core.float().pow(2).mean().sqrt().item())

    def forward_policy(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        use_live_encoder: bool = False,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, core, ptr_ctx, hb, *_ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            use_live_encoder=use_live_encoder,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        return self.policy_from_backbone(self._apply_actor_h3(ctx), core, ptr_ctx, hb, action_mask), ctx

    def forward_bootstrap(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        opp_hand_ids: torch.Tensor | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, _, _, _, _, _, _, _, sem_table, _ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            False,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            allow_empty_deck=allow_empty_deck,
        )
        v_h = self._apply_critic_opp_hand(self._oracle_critic_hidden(ctx, critic_priv), opp_hand_ids, sem_table)
        v_logits = self.critic_hl(v_h).float()
        return self._hl_expected_scalar(v_logits), torch.sigmoid(self._pwin_logit(self._apply_actor_h3(ctx)))

    def forward_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        use_live_encoder: bool = False,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, *_ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            False,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            use_live_encoder=use_live_encoder,
            allow_empty_deck=allow_empty_deck,
        )
        v_h = self._oracle_critic_hidden(ctx, critic_priv)
        return self.critic_win(v_h).squeeze(-1).float(), self._pwin_logit(self._apply_actor_h3(ctx))

    def forward_deferred_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        opp_hand_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        use_live_encoder: bool = True,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deferred exact-MC win heads with live `GTS-IR-Net` & opponent-hand IAAC grounding."""
        ctx, _, _, _, _, _, _, _, sem_table, _ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            False,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            use_live_encoder=use_live_encoder,
            allow_empty_deck=allow_empty_deck,
        )
        v_h = self._oracle_critic_hidden(ctx, critic_priv)
        v_h_iaac = self._apply_critic_opp_hand(v_h, opp_hand_ids, sem_table)
        return (
            self.critic_win(v_h).squeeze(-1).float(),
            self.critic_win_iaac(v_h_iaac).squeeze(-1).float(),
            self._pwin_logit(self._apply_actor_h3(ctx)),
        )

    def forward_deferred_ppg_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        opp_hand_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        use_live_encoder: bool = True,
        ir_slot_dropout: float = 0.0,
        ppg_id_dropout: float = 0.0,
        ppg_char_id_dropout: float = 0.0,
        apply_deck_dropout: bool = True,
        drop_seed: int | torch.Tensor | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deferred exact-MC PPG heads with `bc_kl` policy log-probs and PPG ID dropout."""
        shared_salt: int | torch.Tensor | None = (
            self._make_drop_salt(drop_seed, token_ids.device)
            if (self.training and (ppg_id_dropout > 0.0 or ppg_char_id_dropout > 0.0))
            else drop_seed
        )
        ctx, core, ptr_ctx, hb, _, _, _, _, sem_table, _ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            use_live_encoder=use_live_encoder,
            ir_slot_dropout=ir_slot_dropout,
            ppg_id_dropout=ppg_id_dropout,
            ppg_char_id_dropout=ppg_char_id_dropout,
            apply_deck_dropout=apply_deck_dropout,
            drop_seed=shared_salt,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core, ptr_ctx, hb, action_mask)
        v_h = self._oracle_critic_hidden(ctx, critic_priv)
        v_h_iaac = self._apply_critic_opp_hand(
            v_h, opp_hand_ids, sem_table, ppg_id_dropout=ppg_id_dropout, drop_seed=shared_salt
        )
        return (
            self.critic_win(v_h).squeeze(-1).float(),
            self.critic_win_iaac(v_h_iaac).squeeze(-1).float(),
            self._pwin_logit(ctx_h3),
            lp,
        )

    def forward_r0_aux(
        self,
        token_ids: torch.Tensor,
        my_deck_ids: torch.Tensor | None,
        *,
        use_live_encoder: bool = True,
        ir_slot_dropout: float = 0.0,
        ppg_id_dropout: float = 0.0,
        ppg_char_id_dropout: float = 0.0,
        drop_seed: int | torch.Tensor | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lightweight R0-only aux forward skipping the 8-layer Transformer trunk."""
        sem_table, _ = self._active_sem_table(
            use_live_encoder=use_live_encoder,
            ir_slot_dropout=ir_slot_dropout,
        )
        w_dtype = _compute_dtype(self.static_sem, self.token_fc.weight)
        char_vocab_ids = self.remap_dense_ids(token_ids[:, :TOTAL_CHARS_LEN])
        if self.r0_compiler is not None and my_deck_ids is None and not allow_empty_deck:
            raise ValueError(
                "RetaimNetV9.forward_r0_aux requires `my_deck_ids` when `r0_compiler` is enabled "
                "(pass `allow_empty_deck=True` to explicitly run without deck context)"
            )
        deck_v = self.remap_dense_ids(my_deck_ids) if my_deck_ids is not None else None
        do_drop = self.training and (ppg_id_dropout > 0.0 or ppg_char_id_dropout > 0.0)
        salt = self._make_drop_salt(drop_seed, char_vocab_ids.device) if do_drop else 0

        if (
            self.r0_compiler is None
            or self.r0_speed_head is None
            or self.r0_first_ko_head is None
            or self.r0_duel_oracle_head is None
        ):
            raise ValueError("RetaimNetV9.forward_r0_aux requires `use_r0_deck_compiler=True`")
        c_id = self._embed_ids(char_vocab_ids, w_dtype)
        if do_drop and ppg_char_id_dropout > 0.0:
            c_id = c_id * _hash_id_keep(char_vocab_ids, salt, ppg_char_id_dropout).to(w_dtype).unsqueeze(-1)
        c_sem = self._lookup_sem(char_vocab_ids, sem_table, w_dtype)
        if deck_v is not None:
            d_id = self._embed_ids(deck_v, w_dtype)
            if do_drop and ppg_id_dropout > 0.0:
                d_id = d_id * _hash_id_keep(deck_v, salt, ppg_id_dropout).to(w_dtype).unsqueeze(-1)
            d_sem = self._lookup_sem(deck_v, sem_table, w_dtype)
            d_pres = (deck_v > 0).to(w_dtype).unsqueeze(-1)
        else:
            d_id = d_sem = d_pres = None
        rc = self.r0_compiler(
            c_id,
            c_sem,
            deck_id_vec=d_id,
            deck_sem_vec=d_sem,
            deck_vocab_ids=deck_v,
            deck_present=d_pres,
            bus_prod_table=self.bus_prod,
            bus_cons_table=self.bus_cons,
        )
        z_matchup, z_speed = rc.z_matchup, rc.z_speed
        return (
            self.r0_speed_head(z_speed).squeeze(-1).float(),
            self.r0_first_ko_head(z_matchup).float(),
            self.r0_duel_oracle_head(z_matchup).squeeze(-1).float(),
        )

    def forward_value_and_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        opp_hand_ids: torch.Tensor | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, _, _, _, _, _, _, _, sem_table, _ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            False,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            allow_empty_deck=allow_empty_deck,
        )
        v_h = self._oracle_critic_hidden(ctx, critic_priv)
        v_h_hl = self._apply_critic_opp_hand(v_h, opp_hand_ids, sem_table)
        return (
            self.critic_hl(v_h_hl).float(),
            self.critic_win(v_h).squeeze(-1).float(),
            self._pwin_logit(self._apply_actor_h3(ctx)),
        )

    def forward_rollout(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        opp_hand_ids: torch.Tensor | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core, ptr_ctx, hb, _, _, _, _, sem_table, _ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core, ptr_ctx, hb, action_mask)
        v_h = self._apply_critic_opp_hand(self._oracle_critic_hidden(ctx, critic_priv), opp_hand_ids, sem_table)
        return lp, self._hl_expected_scalar(self.critic_hl(v_h).float()), torch.sigmoid(self._pwin_logit(ctx_h3))

    def forward_search(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, core, ptr_ctx, hb, *_ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        return self.policy_from_backbone(ctx_h3, core, ptr_ctx, hb, action_mask), torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0

    def forward_search_with_belief(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core, ptr_ctx, hb, *_ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        return (
            self.policy_from_backbone(ctx_h3, core, ptr_ctx, hb, action_mask),
            torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0,
            self._belief(ctx_h3),
        )

    def forward_search_with_oracle(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        allow_empty_deck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core, ptr_ctx, hb, *_ = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core, ptr_ctx, hb, action_mask)
        p_win_val = torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0
        oracle_win_val = torch.sigmoid(self.critic_win(self._oracle_critic_hidden(ctx, critic_priv)).squeeze(-1).float()) * 2.0 - 1.0
        return lp, p_win_val, oracle_win_val

    def forward_all(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        my_deck_ids: torch.Tensor | None = None,
        matchup_cache: MatchupCacheV9 | None = None,
        opp_hand_ids: torch.Tensor | None = None,
        use_live_encoder: bool = False,
        ir_slot_dropout: float = 0.0,
        ppg_id_dropout: float = 0.0,
        ppg_char_id_dropout: float = 0.0,
        apply_deck_dropout: bool = False,
        drop_seed: int | torch.Tensor | None = None,
        allow_empty_deck: bool = False,
        include_r0_heads: bool = False,
    ) -> ForwardAllV9Out:
        shared_salt: int | torch.Tensor | None = (
            self._make_drop_salt(drop_seed, token_ids.device)
            if (self.training and (ppg_id_dropout > 0.0 or ppg_char_id_dropout > 0.0))
            else drop_seed
        )
        (
            ctx,
            core,
            ptr_ctx,
            hb,
            mode_probs,
            z_matchup,
            z_speed,
            char_vocab_ids,
            sem_table,
            ir_hidden,
        ) = self.encode_backbone(
            actor_obs,
            token_ids,
            char_equip_ids,
            True,
            my_deck_ids=my_deck_ids,
            matchup_cache=matchup_cache,
            use_live_encoder=use_live_encoder,
            ir_slot_dropout=ir_slot_dropout,
            ppg_id_dropout=ppg_id_dropout,
            ppg_char_id_dropout=ppg_char_id_dropout,
            apply_deck_dropout=apply_deck_dropout,
            drop_seed=shared_salt,
            allow_empty_deck=allow_empty_deck,
        )
        assert core is not None and ptr_ctx is not None and hb is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core, ptr_ctx, hb, action_mask)
        v_h = self._oracle_critic_hidden(ctx, critic_priv)
        v_h_hl = self._apply_critic_opp_hand(
            v_h, opp_hand_ids, sem_table, ppg_id_dropout=ppg_id_dropout, drop_seed=shared_salt
        )
        v_oracle_logits = self.critic_hl(v_h_hl).float()
        oracle_win_logit = self.critic_win(v_h).squeeze(-1).float()
        oracle_win_iaac_logit = self.critic_win_iaac(v_h_hl).squeeze(-1).float()
        p_win_logit = self._pwin_logit(ctx_h3)
        belief_pred = self._belief(ctx_h3)
        w_dtype = _compute_dtype(ctx_h3, self.belief_static_fc1.weight)
        belief_static = self._compute_belief_static(char_vocab_ids, z_matchup, sem_table, w_dtype)
        log_bf = belief_pred - belief_static

        return ForwardAllV9Out(
            log_probs=lp,
            v_oracle_logits=v_oracle_logits,
            oracle_win_logit=oracle_win_logit,
            oracle_win_iaac_logit=oracle_win_iaac_logit,
            p_win_logit=p_win_logit,
            belief_pred=belief_pred,
            belief_static=belief_static,
            log_bf=log_bf,
            mode_probs=mode_probs,
            aux_eor_hp=self.aux_eor_hp(ctx).squeeze(-1).float(),
            aux_eor_ko=self.aux_eor_ko(ctx).float(),
            aux_char_surv=self.aux_char_surv(core[:, :TOTAL_CHARS_LEN, :]).squeeze(-1).float(),
            nrs_pred=self.nrs_head(ctx).float(),
            r0_speed_pred=(
                self.r0_speed_head(z_speed).squeeze(-1).float()
                if (include_r0_heads and self.r0_speed_head is not None)
                else None
            ),
            r0_first_ko_logits=(
                self.r0_first_ko_head(z_matchup).float()
                if (include_r0_heads and self.r0_first_ko_head is not None)
                else None
            ),
            r0_duel_oracle_logit=(
                self.r0_duel_oracle_head(z_matchup).squeeze(-1).float()
                if (include_r0_heads and self.r0_duel_oracle_head is not None)
                else None
            ),
            ir_hidden=ir_hidden,
        )

    def load_from_safetensors_v9(
        self,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        strict: bool = False,
    ) -> dict[str, str]:
        """Load a v9 checkpoint, fail-closed validate metadata, and sync `_id_emb_baked` flag."""
        sd, meta = load_and_verify_safetensors_v9(path, self.cfg, device=device)
        self.load_state_dict(sd, strict=strict)
        self._id_emb_baked = meta.get("id_emb_baked") == "true"
        return meta


def export_safetensors_v9(
    model_or_sd: RetaimNetV9 | dict[str, torch.Tensor],
    path: str | Path,
    cfg: RetaimNetV9Config,
    *,
    dtype: torch.dtype = torch.float32,
    bake_serving: bool = True,
    sidecar_path: str | Path | None = None,
    schema_hash: str | None = None,
    threat_bucket_prefix_hash: str | None = None,
    gts_bus_prefix_hash: str | None = None,
) -> dict[str, str]:
    """Atomically write FP32 PyTorch v9 weights + fail-closed metadata (and optional IR sidecar)."""
    is_model = isinstance(model_or_sd, RetaimNetV9)
    already_baked = model_or_sd._id_emb_baked if is_model else False
    raw_sd = model_or_sd.state_dict() if is_model else model_or_sd

    ir_schema_hash: int | None = None
    prefix_hash: int | None = None
    vocab_hash: str | None = None
    vocab_active_len: int | None = None
    baked_sem: torch.Tensor | None = None

    if is_model and model_or_sd.gts_encoder is not None:
        enc = model_or_sd.gts_encoder
        ir_schema_hash = enc.gts_ir_schema_hash
        prefix_hash = enc.vocab_prefix_hash
        vocab_hash = f"{enc.vocab_hash:#018x}"
        vocab_active_len = enc.vocab_active_len
        if bake_serving:
            was_tr = enc.training
            enc.eval()
            with torch.no_grad():
                out = enc(model_or_sd.static_sem, ir_slot_dropout=0.0, return_hidden=False)
                assert isinstance(out, torch.Tensor)
                baked_sem = out.detach().to(device="cpu", dtype=dtype).contiguous()
            if was_tr:
                enc.train()
        if sidecar_path is not None:
            export_gts_encoder_sidecar(enc, sidecar_path)

    eff_tb_ph = threat_bucket_prefix_hash
    eff_bus_ph = gts_bus_prefix_hash
    if vocab_active_len is not None:
        if eff_tb_ph is None and hasattr(native, "compute_threat_bucket_prefix_hash_py"):
            tb_v = native.compute_threat_bucket_prefix_hash_py(vocab_active_len - 1)
            if tb_v is not None:
                eff_tb_ph = f"{int(tb_v):#018x}"
        bus_hash_fn = (
            getattr(native, "compute_gts_bus_v10_prefix_hash_py", None)
            if (cfg.use_v10_bus_tables or cfg.schema_version == 10)
            else getattr(native, "compute_gts_bus_v9_prefix_hash_py", None)
        )
        if eff_bus_ph is None and bus_hash_fn is not None:
            bus_v = bus_hash_fn(vocab_active_len - 1)
            if bus_v is not None:
                eff_bus_ph = f"{int(bus_v):#018x}"

    clean: dict[str, torch.Tensor] = {}
    for raw_k, v in raw_sd.items():
        k = raw_k.removeprefix("_orig_mod.")
        if bake_serving and any(k.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES):
            continue
        t = v.detach().to(device="cpu", dtype=dtype).contiguous()
        if bake_serving and k == "id_emb.weight" and not already_baked and cfg.id_soft_cap_radius > 0.0:
            t = radial_soft_cap(t, cfg.id_soft_cap_radius).contiguous()
        if bake_serving and k == "gts_sem.weight" and baked_sem is not None:
            t = baked_sem
        clean[k] = t

    if bake_serving and baked_sem is not None and "gts_sem.weight" not in clean:
        clean["gts_sem.weight"] = baked_sem

    meta = cfg.metadata_dict(
        id_emb_baked=(bake_serving or already_baked),
        gts_ir_schema_hash=ir_schema_hash,
        vocab_prefix_hash=prefix_hash,
        vocab_hash=vocab_hash,
        vocab_active_len=vocab_active_len,
        schema_hash=schema_hash,
        threat_bucket_prefix_hash=eff_tb_ph,
        gts_bus_prefix_hash=eff_bus_ph,
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    st_save_file(clean, str(tmp), metadata=meta)
    os.replace(tmp, p)
    return meta


def load_and_verify_safetensors_v9(
    path: str | Path,
    cfg: RetaimNetV9Config,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    strict_meta: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load v9 `.safetensors` weights and fail-closed verify schema/vocab/architecture metadata."""
    expected = cfg.metadata_dict()
    p = Path(path)
    with safe_open(str(p), framework="pt", device=str(device)) as f:
        meta = dict(f.metadata() or {})
        if strict_meta:
            required_keys = (
                "arch",
                "vocab_hash",
                "vocab_prefix_hash",
                "vocab_active_len",
                "gts_ir_schema_hash",
                "schema_hash",
                "threat_bucket_prefix_hash",
                "gts_bus_prefix_hash",
                "dims",
                "d_model",
                "n_heads",
                "n_layers",
                "use_relu_sq",
                "ffn_mult",
                "actor_h3_blocks",
                "critic_h3_blocks",
                "use_gts_ir_net",
                "use_block_attnres",
                "attnres_groups",
                "use_full_bus96",
                "use_r0_deck_compiler",
                "use_adt_modes",
                "bus_channels",
                "r0_d_model",
                "r0_n_heads",
                "r0_n_layers",
                "adt_num_modes",
                "id_soft_cap_radius",
            )
            for key in required_keys:
                got = meta.get(key)
                exp = expected[key]
                if got != exp:
                    raise ValueError(
                        f"Safetensors v9 metadata mismatch for `{key}` in {p}: got={got!r} expected={exp!r}"
                    )
            got_sv = meta.get("schema_version", "9")
            exp_sv = str(cfg.schema_version)
            if got_sv != exp_sv:
                raise ValueError(
                    f"Safetensors v9 metadata mismatch for `schema_version` in {p}: got={got_sv!r} expected={exp_sv!r}"
                )
            for opt_key, opt_default, opt_val in (
                ("use_sheaf_equip", "true", "true" if cfg.use_sheaf_equip else "false"),
                ("use_simple_deck_pool", "false", "true" if cfg.use_simple_deck_pool else "false"),
                ("use_isotropic_96", "false", "true" if cfg.use_isotropic_96 else "false"),
                ("use_peri_ln", "false", "true" if cfg.use_peri_ln else "false"),
            ):
                got_opt = meta.get(opt_key, opt_default)
                if got_opt != opt_val:
                    raise ValueError(
                        f"Safetensors v9 metadata mismatch for `{opt_key}` in {p}: got={got_opt!r} expected={opt_val!r}"
                    )
        state_dict: dict[str, torch.Tensor] = {}
        for k in f.keys():  # noqa: SIM118
            t = f.get_tensor(k)
            if dtype is not None and t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype=dtype)
            state_dict[k] = t
    return state_dict, meta


__all__ = [
    "ARCH_V9_NAME",
    "MY_DECK_SLOTS",
    "MY_DECK_TOK_IDX",
    "NRS_AUX_DIM",
    "R0_SPEED_DIM",
    "BlockAttnRes",
    "ForwardAllV9Out",
    "FullBus96Pass",
    "HybridBlockV9",
    "MatchupCacheV9",
    "R0DeckCompiler",
    "RetaimNetV9",
    "RetaimNetV9Config",
    "export_safetensors_v9",
    "layer_schedule_v9",
    "load_and_verify_safetensors_v9",
    "radial_soft_cap",
]
