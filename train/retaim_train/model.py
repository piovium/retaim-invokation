# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bit-exact PyTorch replica of `crates/retaim-ai/src/model.rs` v6.0-final RetaimNet
(`Alt-A1-Fixed + Qwen Gate + configurable ffn_mult / H3 blocks + g132`).

Key invariants pinned for < 1e-4 FP32 cross-framework parity with Burn `SafetensorsStore`:
- Parameter & submodule names match Burn `RetaimNet` 1:1 (`PyTorchToBurnAdapter` auto-transposes
  2D `nn.Linear.weight` from `[out, in]` to `[in, out]`).
- Non-Param constant buffers (`dense_to_vocab`, `static_sem`, `hl_bin_centers`, `mulligan_bits`)
  are registered with `persistent=False` so they never pollute `.safetensors`.
- Unweighted RMSNorm with `eps = 1e-5` (no learnable gamma).
- `global_fc`, `token_fc`, `ctx_fc`, `critic_fc1`, `pwin_fc1`, and `belief_fc1` ALL apply
  `silu(rms_norm(linear(x)))`.
- `Alt-A1-Fixed` layer schedule (`L=6`: `L0[C+S+F] -> L1[F] -> L2[S+F] -> L3[C+F] -> L4[F] -> L5[S+F]`)
  with shared `cross_kv` projected once from `rms_norm(ctx_tok)`, pre-swap QK-Norm, and Qwen
  per-head post-SDPA sigmoid gates (`self_gate`, `cross_gate`, `ptr_ctx_gate`).
- Reused-KV `[9]x32` pointer cross-attention updating `select_cands[0..5]` and `my_summons[5..9]`
  against the last self-attention layer's `(K, V)`.
- `ctx_fc` pools `[cls_tok, masked_live_core_mean, g_proj]` where `masked_live_core_mean` excludes
  empty pad tokens (`t_feat[:, :31, 0] < 0.5`) AND `REGISTER_TOK_IDX` (`31`), guarding the divisor
  with `clamp_min(1.0)`.
- Configurable `H3` post-pooling residual trunks: `actor_h3_blocks` (default `0`, identity) Pre-RMSNorm
  `ResReLU²` blocks (`actor_h3`) feeding `p_win`, `head_meta`, `ptr_select_q`, and `belief`;
  `critic_h3_blocks` (default `1`) Pre-RMSNorm `ResReLU²` blocks (`critic_h3`) on
  `critic_fc1(cat(ctx, priv))` feeding `critic_hl` and `critic_win`.
- `char_equip_ids` sidecar fuses `eq_vec + slot_vec` (`EMB_DIM=32`) concatenated with
  `static_sem` (`STATIC_SEM_DIM=64`) -> `char_equip_fc(96 -> d)`.
- PyTorch-only train-time `id_dropout` (strict no-op in `.eval()` and Burn) drops non-zero IDs in
  slots `[6..96]` and `char_equip_ids[0..24]` to `0` while preserving `0` padding.
- Masked `log_softmax` always computed in FP32 with `(action_mask - 1.0) * 1e9`.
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

if hasattr(native, "SCHEMA_HASH"):
    assert int(native.SCHEMA_HASH) == _schema.SCHEMA_HASH, (
        f"stale _retaim_native wheel: native.SCHEMA_HASH={int(native.SCHEMA_HASH):#x} "
        f"!= _schema.SCHEMA_HASH={_schema.SCHEMA_HASH:#x} (rebuild via `uv sync`)"
    )

ACTOR_OBS_DIM = native.ACTOR_OBS_DIM
GLOBAL_FEAT_DIM = native.GLOBAL_FEAT_DIM
NUM_ENTITY_TOKENS = native.NUM_ENTITY_TOKENS
CORE_TOKENS = native.CORE_TOKENS
CONTEXT_TOKENS = native.CONTEXT_TOKENS
TOKEN_FEAT_DIM = native.TOKEN_FEAT_DIM
CHAR_EQUIP_SLOTS = native.CHAR_EQUIP_SLOTS
OPP_HAND_SLOTS = int(native.OPP_HAND_SLOTS)
PRIVILEGED_DIM = native.PRIVILEGED_DIM
ACTION_SPACE_SIZE = native.ACTION_SPACE_SIZE
NUM_REROLL_PRESETS = native.NUM_REROLL_PRESETS
PLAY_TARGETS_PER_CARD = native.PLAY_TARGETS_PER_CARD
VOCAB_SIZE = native.VOCAB_SIZE
STATIC_SEM_DIM = native.STATIC_SEM_DIM
HL_NUM_BINS = native.HL_NUM_BINS
HL_VMIN = float(native.HL_VMIN)
HL_VMAX = float(native.HL_VMAX)

MY_CHARS_LEN = 3
OPP_CHARS_LEN = 3
TOTAL_CHARS_LEN = MY_CHARS_LEN + OPP_CHARS_LEN
MY_HANDS_LEN = 10
MULLIGAN_HAND_LEN = 5
MULLIGAN_MASKS_LEN = 32
INNATE_SKILLS_LEN = 4
ACTIVE_SKILLS_ALL_LEN = 5
MY_SUPPORTS_LEN = 4
MY_SUMMONS_LEN = 4
OPP_SUMMONS_LEN = 4
SELECT_CANDS_LEN = 5
EMB_DIM = 32
TOKEN_IN_DIM = TOKEN_FEAT_DIM + EMB_DIM + STATIC_SEM_DIM
CHAR_EQUIP_IN_DIM = EMB_DIM + STATIC_SEM_DIM
PTR_DIM = 32
PTR_CTX_LEN = SELECT_CANDS_LEN + MY_SUMMONS_LEN  # 9
HEAD_META_DIM = 1 + 1 + NUM_REROLL_PRESETS + SELECT_CANDS_LEN
REGISTER_TOK_IDX = int(getattr(native, "REGISTER_TOK_IDX", 31))  # matches encoder::REGISTER_TOK_IDX (`CORE_TOKENS - 1`)

MY_CHARS_TOK_START = native.MY_CHARS_TOK_START
OPP_CHARS_TOK_START = native.OPP_CHARS_TOK_START
MY_HANDS_TOK_START = native.MY_HANDS_TOK_START
ACTIVE_SKILLS_TOK_START = native.ACTIVE_SKILLS_TOK_START
MY_SUPPORTS_TOK_START = native.MY_SUPPORTS_TOK_START
OPP_SUMMONS_TOK_START = native.OPP_SUMMONS_TOK_START
GLOBAL_CLS_TOK_IDX = native.GLOBAL_CLS_TOK_IDX
HAND_BANK_FEAT_START = native.HAND_BANK_FEAT_START
HAND_BANK_FEAT_END = native.HAND_BANK_FEAT_END
MY_SUMMONS_CTX_START = native.MY_SUMMONS_TOK_START - CORE_TOKENS
SELECT_CANDS_CTX_START = native.SELECT_CANDS_TOK_START - CORE_TOKENS

assert REGISTER_TOK_IDX == CORE_TOKENS - 1
assert SELECT_CANDS_CTX_START == 0
assert MY_SUMMONS_CTX_START == SELECT_CANDS_LEN
assert PTR_CTX_LEN == 9

_DEFAULT_DIMS_STR = (
    f"{ACTOR_OBS_DIM},{NUM_ENTITY_TOKENS},{TOKEN_FEAT_DIM},{ACTION_SPACE_SIZE},{PRIVILEGED_DIM},{STATIC_SEM_DIM}"
)
SAFETENSORS_DIMS_STR = str(getattr(native, "SAFETENSORS_DIMS_STR", _DEFAULT_DIMS_STR))
assert SAFETENSORS_DIMS_STR == _DEFAULT_DIMS_STR
RMS_EPS = 1e-5


def layer_schedule(layer: int, n_layers: int) -> tuple[bool, bool]:
    """Return `(has_cross, has_self)` for the `Alt-A1-Fixed` HybridBlock schedule.

    For `L=6`: `L0[C+S+F] -> L1[F] -> L2[S+F] -> L3[C+F] -> L4[F] -> L5[S+F]`.
    Always sets `has_self=True` on `layer == n_layers - 1` for reused-KV `ptr_ctx`.
    """
    is_mid_cross = n_layers >= 4 and layer == n_layers // 2
    has_cross = (layer == 0) or is_mid_cross
    has_self = (
        (layer == 0)
        or ((layer % 2 == 0) and not is_mid_cross and (layer + 2 < n_layers))
        or (layer == n_layers - 1)
    )
    return has_cross, has_self


@dataclass(frozen=True)
class RetaimNetConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    use_relu_sq: bool = True
    ffn_mult: int = 2
    actor_h3_blocks: int = 0
    critic_h3_blocks: int = 1
    id_dropout: float = 0.0
    attn_backend: str = "efficient"  # "efficient" | "sdpa" | "flex" | "math"
    use_critic_opp_hand: bool = False

    def metadata_dict(self) -> dict[str, str]:
        return {
            "arch": native.ARCH_NAME,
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
            "weight_layout": "pytorch",
        }


class ForwardAllOut(NamedTuple):
    log_probs: torch.Tensor        # [B, 122] FP32
    v_oracle_logits: torch.Tensor  # [B, 31]  FP32
    oracle_win_logit: torch.Tensor # [B]      FP32
    p_win_logit: torch.Tensor      # [B]      FP32
    belief_pred: torch.Tensor      # [B, 64]  FP32
    aux_eor_hp: torch.Tensor       # [B]      FP32
    aux_eor_ko: torch.Tensor       # [B, 2]   FP32 [opp_ko_us, we_ko_opp]
    aux_char_surv: torch.Tensor    # [B, 6]   FP32


def _compute_dtype(x: torch.Tensor, fallback_weight: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return fallback_weight.dtype


def rms_norm(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight=None, eps=eps)


_flex_attn_fn = None


def _get_flex_attention():
    global _flex_attn_fn
    if _flex_attn_fn is None:
        from torch.nn.attention.flex_attention import flex_attention

        _flex_attn_fn = flex_attention
    return _flex_attn_fn


def _cross_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ctx_bias: torch.Tensor,
    backend: str,
) -> torch.Tensor:
    if backend == "flex" and q.is_cuda:
        flex = _get_flex_attention()
        bias_2d = ctx_bias.squeeze(1).squeeze(1)  # [B, 64]

        def score_mod(score, b, _h, _q_idx, kv_idx):
            return score + bias_2d[b, kv_idx]

        return flex(q, k, v, score_mod=score_mod)
    if backend == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_bias)
    if backend in ("efficient", "hybrid") and q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_bias)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_bias)


def _self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, backend: str) -> torch.Tensor:
    if backend == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v)
    if backend in ("sdpa", "hybrid") and q.is_cuda:
        # Measured on Blackwell sm_120 (B=16384, h=6, hd=64, BF16): cuDNN SDPA beats Flash/auto
        # by 14% on unmasked 32x32 (8.96 vs 10.41 ms) and 19% on 9x32 (6.54 vs 8.08 ms).
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)
    if backend == "efficient" and q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


class ResReLuSqBlock(nn.Module):
    """Pre-RMSNorm residual `ReLU²` MLP block (`x + fc2(relu(fc1(rms_norm(x)))**2)`)."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = F.relu(self.fc1(rms_norm(x)))
        return x + self.fc2(r * r)


class HybridBlock(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        use_relu_sq: bool,
        ffn_mult: int,
        has_cross: bool,
        has_self: bool,
        attn_backend: str,
    ) -> None:
        super().__init__()
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, d // self.n_heads)
        self.use_relu_sq = use_relu_sq
        self.has_cross = has_cross
        self.has_self = has_self
        self.attn_backend = attn_backend
        # Ungated ReLU² uses `d * ffn_mult` (default 2d, optional 3d iso-param with SwiGLU 2d).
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
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq, d = x.shape

        # 1. Core -> Context Cross-Attention (32 x 64, shared K/V, additive bias, Qwen gate)
        if self.cross_q is not None and self.cross_gate is not None and self.cross_o is not None:
            h_c = rms_norm(x)
            q_c = rms_norm(self.cross_q(h_c).view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            cross_out = _cross_attention(q_c, k_ctx, v_ctx, ctx_bias, self.attn_backend).transpose(1, 2)
            c_gate = torch.sigmoid(self.cross_gate(h_c)).unsqueeze(-1)
            x = x + self.cross_o((cross_out * c_gate).reshape(bsz, seq, d))

        # 2. Core Self-Attention (32 x 32, pre-swap QK-Norm, Qwen gate)
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.qkv is not None and self.self_gate is not None and self.o_proj is not None:
            h_s = rms_norm(x)
            q_raw, k_raw, v_raw = self.qkv(h_s).chunk(3, dim=-1)
            q = rms_norm(q_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            k = rms_norm(k_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            v = v_raw.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            if return_kv:
                kv_out = (k, v)
            self_out = _self_attention(q, k, v, self.attn_backend).transpose(1, 2)
            s_gate = torch.sigmoid(self.self_gate(h_s)).unsqueeze(-1)
            x = x + self.o_proj((self_out * s_gate).reshape(bsz, seq, d))

        # 3. FFN (Core 32 tokens only)
        h_f = rms_norm(x)
        if self.use_relu_sq:
            assert self.relu_fc1 is not None and self.relu_fc2 is not None
            r = F.relu(self.relu_fc1(h_f))
            ff = self.relu_fc2(r * r)
        else:
            assert self.gate_up is not None and self.down is not None
            gate, up = self.gate_up(h_f).chunk(2, dim=-1)
            ff = self.down(F.silu(gate) * up)
        return x + ff, kv_out


class RetaimNet(nn.Module):
    def __init__(self, cfg: RetaimNetConfig) -> None:
        super().__init__()
        if cfg.n_layers < 1:
            raise ValueError(f"RetaimNet requires n_layers >= 1, got {cfg.n_layers}")
        if cfg.ffn_mult < 1:
            raise ValueError(f"RetaimNet requires ffn_mult >= 1, got {cfg.ffn_mult}")
        if cfg.actor_h3_blocks < 0:
            raise ValueError(f"RetaimNet requires actor_h3_blocks >= 0, got {cfg.actor_h3_blocks}")
        if cfg.critic_h3_blocks < 0:
            raise ValueError(f"RetaimNet requires critic_h3_blocks >= 0, got {cfg.critic_h3_blocks}")
        if not (0.0 <= cfg.id_dropout < 1.0):
            raise ValueError(f"RetaimNet requires id_dropout in [0.0, 1.0), got {cfg.id_dropout}")

        self.cfg = cfg
        d = cfg.d_model
        n_heads = max(1, cfg.n_heads)
        d_pwin = max(1, d // 2)
        self.n_heads = n_heads
        self.head_dim = max(1, d // n_heads)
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

        # Trainable parameters matching Burn `RetaimNet` 1:1
        self.id_emb = nn.Embedding(cfg.vocab_size, EMB_DIM)
        self.equip_slot_emb = nn.Embedding(4, EMB_DIM)
        self.char_equip_fc = nn.Linear(CHAR_EQUIP_IN_DIM, d, bias=False)

        self.global_fc = nn.Linear(GLOBAL_FEAT_DIM, d, bias=True)
        self.token_fc = nn.Linear(TOKEN_IN_DIM, d, bias=False)

        self.core_pos_emb = nn.Embedding(CORE_TOKENS, d)
        self.ctx_pos_emb = nn.Embedding(CONTEXT_TOKENS, d)

        self.cross_kv = nn.Linear(d, d * 2, bias=False)
        self.blocks = nn.ModuleList(
            [
                HybridBlock(
                    d=d,
                    n_heads=n_heads,
                    use_relu_sq=cfg.use_relu_sq,
                    ffn_mult=cfg.ffn_mult,
                    has_cross=layer_schedule(i, cfg.n_layers)[0],
                    has_self=layer_schedule(i, cfg.n_layers)[1],
                    attn_backend=cfg.attn_backend,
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
        # Optional training-only IAAC residual feeding `critic_hl` ONLY (stripped on export -> 0 serving cost).
        self.critic_opp_hand_fc: nn.Linear | None = None
        self.critic_opp_hand_proj: nn.Linear | None = None
        if cfg.use_critic_opp_hand:
            self.critic_opp_hand_fc = nn.Linear(EMB_DIM + STATIC_SEM_DIM, d, bias=True)
            self.critic_opp_hand_proj = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.critic_opp_hand_proj.weight)

        self.pwin_fc1 = nn.Linear(d, d_pwin, bias=True)
        self.pwin_fc2 = nn.Linear(d_pwin, 1, bias=True)

        self.belief_fc1 = nn.Linear(d, d, bias=True)
        self.belief_fc2 = nn.Linear(d, PRIVILEGED_DIM, bias=True)

        self.aux_eor_hp = nn.Linear(d, 1, bias=True)
        self.aux_eor_ko = nn.Linear(d, 2, bias=True)
        self.aux_char_surv = nn.Linear(d, 1, bias=True)

        # Clean v6.0-final embedding initialization (padding row 0 zeroed).
        nn.init.normal_(self.id_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()
        nn.init.normal_(self.core_pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.ctx_pos_emb.weight, mean=0.0, std=0.02)

    def _remap_dense_ids(self, dense_ids: torch.Tensor) -> torch.Tensor:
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

    def encode_backbone(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        need_policy_tensors: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        bsz = actor_obs.shape[0]
        w_dtype = _compute_dtype(actor_obs, self.token_fc.weight)
        obs = actor_obs.to(w_dtype) if actor_obs.dtype != w_dtype else actor_obs

        # Look up dense->vocab IDs and static semantic priors BEFORE ID dropout so
        # `id_dropout` masks ONLY learned `id_vec`/`eq_vec`, keeping `STATIC_SEM` intact.
        eq_present_4d = (char_equip_ids > 0).to(w_dtype).view(bsz, TOTAL_CHARS_LEN, 4, 1)
        raw_ids_all = torch.cat((token_ids, char_equip_ids), dim=1)  # [B, 120]
        raw_mapped_all = self._remap_dense_ids(raw_ids_all)

        tok_keep_3d: torch.Tensor | None = None
        eq_keep_4d: torch.Tensor | None = None

        # PyTorch train-only ID dropout on non-char tokens [6..96] & char_equip_ids [0..24],
        # preserving 0 padding and keeping `STATIC_SEM` intact. Strict no-op in `.eval()` and Burn.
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

        # Additive padding bias for Context 64 (`OPP_DECK_TOK_IDX = 95` is always present)
        ctx_present = t_feat[:, CORE_TOKENS:NUM_ENTITY_TOKENS, 0]
        mask_scale = 1e4 if w_dtype == torch.float16 else 1e9
        ctx_bias = ((ctx_present < 0.5).to(w_dtype) * (-mask_scale)).view(bsz, 1, 1, CONTEXT_TOKENS).contiguous()

        hand_bank_oh = (
            t_feat[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, HAND_BANK_FEAT_START:HAND_BANK_FEAT_END]
            if need_policy_tensors
            else None
        )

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
        char_eq_sum = ((eq_vec + slot_vec) * eq_present_4d).sum(dim=2)
        char_eq_sem_sum = (eq_sem * eq_present_4d).sum(dim=2)
        char_eq_proj = self.char_equip_fc(torch.cat((char_eq_sum, char_eq_sem_sum), dim=2))

        chars_fused = e_tok_raw[:, :TOTAL_CHARS_LEN, :] + char_eq_proj
        core_raw = torch.cat((chars_fused, e_tok_raw[:, TOTAL_CHARS_LEN:CORE_TOKENS, :]), dim=1)
        ctx_tok_raw = e_tok_raw[:, CORE_TOKENS:NUM_ENTITY_TOKENS, :]

        core = core_raw + self.core_pos_emb.weight.to(w_dtype).unsqueeze(0) + g_proj.unsqueeze(1)
        ctx_tok = ctx_tok_raw + self.ctx_pos_emb.weight.to(w_dtype).unsqueeze(0)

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
            )
            if kv_opt is not None:
                last_self_kv = kv_opt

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
        # Masked live-Core mean excluding empty pad tokens and `REGISTER_TOK_IDX` (31)
        core_live_sum = (core[:, :REGISTER_TOK_IDX, :] * core_live).sum(dim=1)
        core_live_denom = core_live.sum(dim=1).clamp_min(1.0)
        core_mean = core_live_sum / core_live_denom
        ctx = F.silu(rms_norm(self.ctx_fc(torch.cat((cls_tok, core_mean, g_proj), dim=1))))

        if need_policy_tensors:
            return ctx, core, ptr_ctx, hand_bank_oh
        return ctx, None, None, None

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
        mapped = self._remap_dense_ids(opp_hand_ids)
        valid = (opp_hand_ids > 0).unsqueeze(-1).to(v_h.dtype)
        oh_emb = torch.cat(
            (self._embed_ids(mapped, v_h.dtype), self._lookup_static_sem(mapped, v_h.dtype)),
            dim=-1,
        )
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask)
        return lp, ctx

    def forward_bootstrap(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, _, _, _ = self.encode_backbone(actor_obs, token_ids, char_equip_ids, False)
        ctx_h3 = self._apply_actor_h3(ctx)
        v_logits = self._oracle_hl_only(ctx, critic_priv, opp_hand_ids=opp_hand_ids)
        return self._hl_expected_scalar(v_logits), torch.sigmoid(self._pwin_logit(ctx_h3))

    def forward_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(oracle_win_logit [B], p_win_logit [B])` for deferred exact-MC supervision."""
        ctx, _, _, _ = self.encode_backbone(actor_obs, token_ids, char_equip_ids, False)
        ctx_h3 = self._apply_actor_h3(ctx)
        return self._oracle_win_only(ctx, critic_priv), self._pwin_logit(ctx_h3)

    def forward_value_and_win_heads(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(v_oracle_logits [B, 31], oracle_win_logit [B], p_win_logit [B])` from one backbone pass."""
        ctx, _, _, _ = self.encode_backbone(actor_obs, token_ids, char_equip_ids, False)
        ctx_h3 = self._apply_actor_h3(ctx)
        v_oracle_logits, oracle_win_logit = self._oracle_heads(
            ctx, critic_priv, opp_hand_ids=opp_hand_ids
        )
        return v_oracle_logits, oracle_win_logit, self._pwin_logit(ctx_h3)

    def forward_rollout(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        opp_hand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(log_probs [B, 122], value [B])` where `value = 2 * sigmoid(p_win_logit) - 1`."""
        ctx, core_out, ptr_ctx, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask)
        value = torch.sigmoid(self._pwin_logit(ctx_h3)) * 2.0 - 1.0
        return lp, value

    def forward_search_with_belief(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ptr_ctx, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask)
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
        opp_hand_ids: torch.Tensor | None = None,
    ) -> ForwardAllOut:
        ctx, core_out, ptr_ctx, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ptr_ctx is not None and hand_bank_oh is not None
        ctx_h3 = self._apply_actor_h3(ctx)
        lp = self.policy_from_backbone(ctx_h3, core_out, ptr_ctx, hand_bank_oh, action_mask)
        v_oracle_logits, oracle_win_logit = self._oracle_heads(ctx, critic_priv, opp_hand_ids=opp_hand_ids)
        p_win_logit = self._pwin_logit(ctx_h3)
        belief_pred = self._belief(ctx_h3)

        aux_eor_hp = self.aux_eor_hp(ctx).squeeze(-1).float()
        aux_eor_ko = self.aux_eor_ko(ctx).float()
        aux_char_surv = self.aux_char_surv(core_out[:, :TOTAL_CHARS_LEN, :]).squeeze(-1).float()
        return ForwardAllOut(
            log_probs=lp,
            v_oracle_logits=v_oracle_logits,
            oracle_win_logit=oracle_win_logit,
            p_win_logit=p_win_logit,
            belief_pred=belief_pred,
            aux_eor_hp=aux_eor_hp,
            aux_eor_ko=aux_eor_ko,
            aux_char_surv=aux_char_surv,
        )


def export_safetensors(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    cfg: RetaimNetConfig,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Atomically write FP32 PyTorch weights + mandatory parity metadata to `.safetensors`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    # Strip any `_orig_mod.` prefix added by `torch.compile`, and strip training-only
    # `critic_opp_hand_*` IAAC residual weights so exported checkpoints stay 100% Burn/Metal compatible.
    clean = {
        k.removeprefix("_orig_mod."): v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in state_dict.items()
        if not k.removeprefix("_orig_mod.").startswith("critic_opp_hand_")
    }
    st_save_file(clean, str(tmp), metadata=cfg.metadata_dict())
    os.replace(tmp, p)


def load_and_verify_safetensors(
    path: str | Path,
    cfg: RetaimNetConfig,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    *,
    allow_legacy_arch: bool = False,
) -> dict[str, torch.Tensor]:
    """Load a `.safetensors` checkpoint and fail-closed validate its header metadata.

    Always validates `arch`, `vocab_hash`, `dims`, `d_model`, `n_heads`, `n_layers`, and
    `use_relu_sq`. When `meta["arch"] == native.ARCH_NAME`, also strictly validates
    `ffn_mult`, `actor_h3_blocks`, and `critic_h3_blocks`. Set `allow_legacy_arch=True`
    to read legacy checkpoints whose `arch` differs from `native.ARCH_NAME`.
    """
    expected = cfg.metadata_dict()
    p = Path(path)
    with safe_open(str(p), framework="pt", device=str(device)) as f:
        meta = f.metadata() or {}
        file_arch = meta.get("arch")
        if file_arch is None:
            raise ValueError(f"Safetensors {p} is missing required metadata key `arch`")
        if file_arch != expected["arch"] and not allow_legacy_arch:
            raise ValueError(
                f"Safetensors metadata mismatch for `arch` in {p}: "
                f"got={file_arch!r} expected={expected['arch']!r}"
            )
        required_keys: tuple[str, ...] = (
            "vocab_hash",
            "dims",
            "d_model",
            "n_heads",
            "n_layers",
            "use_relu_sq",
        )
        if file_arch == native.ARCH_NAME:
            required_keys = (*required_keys, "ffn_mult", "actor_h3_blocks", "critic_h3_blocks")
        for key in required_keys:
            got = meta.get(key)
            exp = expected[key]
            if got != exp:
                raise ValueError(
                    f"Safetensors metadata mismatch for `{key}` in {p}: got={got!r} expected={exp!r}"
                )
        state_dict: dict[str, torch.Tensor] = {}
        for k in f.keys():  # noqa: SIM118  # safetensors.safe_open is not directly iterable
            t = f.get_tensor(k)
            if dtype is not None and t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype=dtype)
            state_dict[k] = t
    return state_dict


def verify_attention_backward(cfg: RetaimNetConfig, device: torch.device, amp_dtype: torch.dtype | None) -> None:
    """Startup check ensuring selected SDPA/Flex attention backward matches MATH with finite grads."""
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

        m_ref = RetaimNet(RetaimNetConfig(**{**cfg.__dict__, "attn_backend": "math"})).to(device)
        m_tst = RetaimNet(cfg).to(device)
        m_tst.load_state_dict(m_ref.state_dict())

        def run_once(m: RetaimNet) -> dict[str, torch.Tensor]:
            # Re-seed per pass so stochastic training layers (e.g. id_dropout) share identical masks.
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
            loss.backward()
            return {n: p.grad.detach().float() for n, p in m.named_parameters() if p.grad is not None}

        g_ref = run_once(m_ref)
        g_tst = run_once(m_tst)
        max_rel = 0.0
        for name, gr in g_ref.items():
            gt = g_tst[name]
            if not torch.isfinite(gt).all():
                raise RuntimeError(f"Non-finite gradient in `{name}` with attn_backend={cfg.attn_backend}")
            diff = (gt - gr).abs().max().item()
            denom = max(1.0, gr.abs().max().item())
            max_rel = max(max_rel, diff / denom)
        if max_rel > 0.05:
            raise RuntimeError(
                f"Attention backward mismatch vs MATH for backend={cfg.attn_backend} dtype={amp_dtype}: max_rel={max_rel:.4f}"
            )
