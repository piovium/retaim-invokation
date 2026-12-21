# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bit-exact PyTorch replica of `crates/retaim-ai/src/model.rs` v5.0 RetaimNet.

Key invariants pinned for < 1e-4 FP32 cross-framework parity with Burn `SafetensorsStore`:
- Parameter & submodule names match Burn `RetaimNet` 1:1 (`PyTorchToBurnAdapter` auto-transposes
  2D `nn.Linear.weight` from `[out, in]` to `[in, out]`).
- Non-Param constant buffers (`dense_to_vocab`, `static_sem`, `hl_bin_centers`, `mulligan_bits`)
  are registered with `persistent=False` so they never pollute `.safetensors`.
- Unweighted RMSNorm with `eps = 1e-5` (no learnable gamma).
- Asymmetric norm placement: `global_fc`, `token_fc`, `ctx_fc`, `critic_fc1`, `pwin_fc1` apply
  `silu(rms_norm(linear(x)))`, while `belief_fc1` applies `silu(linear(x))` with NO `rms_norm`.
- 2-hop cross-attention (`layer == 0 or layer == n_layers - 1`) with shared `cross_kv` projected
  once from `rms_norm(ctx_tok)`, QK-Norm on `Q`, `K`, and `K_ctx`.
- Masked `log_softmax` always computed in FP32 with `(action_mask - 1.0) * 1e9`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

from . import _retaim_native as native

ACTOR_OBS_DIM = native.ACTOR_OBS_DIM
GLOBAL_FEAT_DIM = native.GLOBAL_FEAT_DIM
NUM_ENTITY_TOKENS = native.NUM_ENTITY_TOKENS
CORE_TOKENS = native.CORE_TOKENS
CONTEXT_TOKENS = native.CONTEXT_TOKENS
TOKEN_FEAT_DIM = native.TOKEN_FEAT_DIM
CHAR_EQUIP_SLOTS = native.CHAR_EQUIP_SLOTS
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
PTR_DIM = 32
HEAD_META_DIM = 1 + 1 + NUM_REROLL_PRESETS + SELECT_CANDS_LEN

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

SAFETENSORS_DIMS_STR = "2368,96,24,122,64"
RMS_EPS = 1e-5


@dataclass(frozen=True)
class RetaimNetConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    use_relu_sq: bool = True
    attn_backend: str = "efficient"  # "efficient" | "sdpa" | "flex" | "math"

    def metadata_dict(self) -> dict[str, str]:
        return {
            "arch": native.ARCH_NAME,
            "vocab_hash": native.VOCAB_HASH_HEX,
            "dims": SAFETENSORS_DIMS_STR,
            "d_model": str(self.d_model),
            "n_heads": str(self.n_heads),
            "n_layers": str(self.n_layers),
            "use_relu_sq": "true" if self.use_relu_sq else "false",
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
    if backend == "efficient" and q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_bias)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_bias)


def _self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, backend: str) -> torch.Tensor:
    if backend == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v)
    if backend == "efficient" and q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


class HybridBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, use_relu_sq: bool, has_cross: bool, attn_backend: str) -> None:
        super().__init__()
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, d // self.n_heads)
        self.use_relu_sq = use_relu_sq
        self.has_cross = has_cross
        self.attn_backend = attn_backend
        d_ff = d * 2

        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        if has_cross:
            self.cross_q: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cross_o: nn.Linear | None = nn.Linear(d, d, bias=False)
        else:
            self.cross_q = None
            self.cross_o = None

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
    ) -> torch.Tensor:
        bsz, seq, d = x.shape

        # 1. Core Self-Attention (32 x 32) with pre-swap QK-Norm
        h1 = rms_norm(x)
        q_raw, k_raw, v_raw = self.qkv(h1).chunk(3, dim=-1)
        q = rms_norm(q_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
        k = rms_norm(k_raw.view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v_raw.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        self_out = _self_attention(q, k, v, self.attn_backend).transpose(1, 2).reshape(bsz, seq, d)
        x = x + self.o_proj(self_out)

        # 2. 2-Hop Core -> Context Cross-Attention (32 x 64, shared K/V, additive bias)
        if self.cross_q is not None and self.cross_o is not None:
            h2 = rms_norm(x)
            q_c = rms_norm(self.cross_q(h2).view(bsz, seq, self.n_heads, self.head_dim)).transpose(1, 2)
            cross_out = (
                _cross_attention(q_c, k_ctx, v_ctx, ctx_bias, self.attn_backend)
                .transpose(1, 2)
                .reshape(bsz, seq, d)
            )
            x = x + self.cross_o(cross_out)

        # 3. FFN (Core 32 tokens only)
        h3 = rms_norm(x)
        if self.use_relu_sq:
            assert self.relu_fc1 is not None and self.relu_fc2 is not None
            r = F.relu(self.relu_fc1(h3))
            ff = self.relu_fc2(r * r)
        else:
            assert self.gate_up is not None and self.down is not None
            gate, up = self.gate_up(h3).chunk(2, dim=-1)
            ff = self.down(F.silu(gate) * up)
        return x + ff


class RetaimNet(nn.Module):
    def __init__(self, cfg: RetaimNetConfig) -> None:
        super().__init__()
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
        self.char_equip_fc = nn.Linear(EMB_DIM, d, bias=False)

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
                    has_cross=(i == 0 or i + 1 == cfg.n_layers),
                    attn_backend=cfg.attn_backend,
                )
                for i in range(cfg.n_layers)
            ]
        )

        self.ctx_fc = nn.Linear(d * 3, d, bias=True)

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

        self.pwin_fc1 = nn.Linear(d, d_pwin, bias=True)
        self.pwin_fc2 = nn.Linear(d_pwin, 1, bias=True)

        self.belief_fc1 = nn.Linear(d, d, bias=True)
        self.belief_fc2 = nn.Linear(d, PRIVILEGED_DIM, bias=True)

        self.aux_eor_hp = nn.Linear(d, 1, bias=True)
        self.aux_eor_ko = nn.Linear(d, 2, bias=True)
        self.aux_char_surv = nn.Linear(d, 1, bias=True)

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

        g_feat = obs[:, :GLOBAL_FEAT_DIM]
        t_feat = obs[:, GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM].view(
            bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM
        )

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

        ids_all = torch.cat((token_ids, char_equip_ids), dim=1)  # [B, 120]
        mapped_all = self._remap_dense_ids(ids_all)
        tok_mapped = mapped_all[:, :NUM_ENTITY_TOKENS]
        eq_mapped = mapped_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS]

        emb_all = self._embed_ids(mapped_all, w_dtype)
        id_vec = emb_all[:, :NUM_ENTITY_TOKENS, :]
        sem_vec = self._lookup_static_sem(tok_mapped, w_dtype)
        t_in = torch.cat((t_feat, id_vec, sem_vec), dim=2)  # [B, 96, 88]
        e_tok_raw = F.silu(rms_norm(self.token_fc(t_in)))  # [B, 96, D]

        eq_present_4d = (char_equip_ids > 0).to(w_dtype).view(bsz, TOTAL_CHARS_LEN, 4, 1)
        eq_vec = emb_all[:, NUM_ENTITY_TOKENS : NUM_ENTITY_TOKENS + CHAR_EQUIP_SLOTS, :].view(
            bsz, TOTAL_CHARS_LEN, 4, EMB_DIM
        )
        slot_vec = self.equip_slot_emb.weight.to(w_dtype).view(1, 1, 4, EMB_DIM)
        char_eq_sum = ((eq_vec + slot_vec) * eq_present_4d).sum(dim=2)
        char_eq_proj = self.char_equip_fc(char_eq_sum)

        chars_fused = e_tok_raw[:, :TOTAL_CHARS_LEN, :] + char_eq_proj
        core_raw = torch.cat((chars_fused, e_tok_raw[:, TOTAL_CHARS_LEN:CORE_TOKENS, :]), dim=1)
        ctx_tok_raw = e_tok_raw[:, CORE_TOKENS:NUM_ENTITY_TOKENS, :]

        core = core_raw + self.core_pos_emb.weight.to(w_dtype).unsqueeze(0) + g_proj.unsqueeze(1)
        ctx_tok = ctx_tok_raw + self.ctx_pos_emb.weight.to(w_dtype).unsqueeze(0)

        # Shared Context 64 K/V projected + QK-Normed once before the L blocks
        kc_raw, vc_raw = self.cross_kv(rms_norm(ctx_tok)).chunk(2, dim=-1)
        k_ctx = rms_norm(kc_raw.view(bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim)).transpose(1, 2)
        v_ctx = vc_raw.view(bsz, CONTEXT_TOKENS, self.n_heads, self.head_dim).transpose(1, 2)

        for blk in self.blocks:
            core = blk(core, k_ctx, v_ctx, ctx_bias)

        cls_tok = core[:, GLOBAL_CLS_TOK_IDX, :]
        core_mean = core.mean(dim=1)
        ctx = F.silu(rms_norm(self.ctx_fc(torch.cat((cls_tok, core_mean, g_proj), dim=1))))

        if need_policy_tensors:
            return ctx, core, ctx_tok, hand_bank_oh
        return ctx, None, None, None

    def policy_from_backbone(
        self,
        ctx: torch.Tensor,
        core_out: torch.Tensor,
        ctx_tok: torch.Tensor,
        hand_bank_oh: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = ctx.shape[0]
        w_dtype = _compute_dtype(ctx, self.ptr_card_q.weight)

        my_chars = core_out[:, MY_CHARS_TOK_START : MY_CHARS_TOK_START + MY_CHARS_LEN, :]
        opp_chars = core_out[:, OPP_CHARS_TOK_START : OPP_CHARS_TOK_START + OPP_CHARS_LEN, :]
        my_hands = core_out[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, :]
        active_skills = core_out[:, ACTIVE_SKILLS_TOK_START : ACTIVE_SKILLS_TOK_START + ACTIVE_SKILLS_ALL_LEN, :]
        my_supports = core_out[:, MY_SUPPORTS_TOK_START : MY_SUPPORTS_TOK_START + MY_SUPPORTS_LEN, :]
        opp_summons = core_out[:, OPP_SUMMONS_TOK_START : OPP_SUMMONS_TOK_START + OPP_SUMMONS_LEN, :]
        my_summons = ctx_tok[:, MY_SUMMONS_CTX_START : MY_SUMMONS_CTX_START + MY_SUMMONS_LEN, :]
        select_cands = ctx_tok[:, SELECT_CANDS_CTX_START : SELECT_CANDS_CTX_START + SELECT_CANDS_LEN, :]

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

        # Stack 5 banks -> [B, 5, 4, 32] or compute directly with routed weight
        s_my_char = torch.bmm(q_card, k_my_char.transpose(1, 2)) * self.ptr_scale
        s_opp_char = torch.bmm(q_card, k_opp_char.transpose(1, 2)) * self.ptr_scale
        s_my_supp = torch.bmm(q_card, k_my_supp.transpose(1, 2)) * self.ptr_scale
        s_my_summ = torch.bmm(q_card, k_my_summ.transpose(1, 2)) * self.ptr_scale
        s_opp_summ = torch.bmm(q_card, k_opp_summ.transpose(1, 2)) * self.ptr_scale

        hb = hand_bank_oh.to(w_dtype) if hand_bank_oh.dtype != w_dtype else hand_bank_oh
        target_scores = (
            s_my_char * hb[:, :, 0:1]
            + s_opp_char * hb[:, :, 1:2]
            + s_my_supp * hb[:, :, 2:3]
            + s_my_summ * hb[:, :, 3:4]
            + s_opp_summ * hb[:, :, 4:5]
        )
        play_logits = torch.cat((play_notarget, target_scores), dim=2).reshape(
            bsz, MY_HANDS_LEN * PLAY_TARGETS_PER_CARD
        )

        head_meta = self.head_meta(ctx)  # [B, 23]
        declare_end_logit = head_meta[:, 0:1]

        mull_w = self.ptr_mulligan(my_hands[:, :MULLIGAN_HAND_LEN, :]).squeeze(-1)
        mull_bits = self.mulligan_bits.to(mull_w.dtype)
        mulligan_logits = mull_w @ mull_bits + head_meta[:, 1:2]

        reroll_logits = head_meta[:, 2:18]

        sel_q = self.ptr_select_q(ctx).unsqueeze(1)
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

    def _oracle_heads(self, ctx: torch.Tensor, priv_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pv = priv_vec.to(ctx.dtype) if priv_vec.dtype != ctx.dtype else priv_vec
        v_h = F.silu(rms_norm(self.critic_fc1(torch.cat((ctx, pv), dim=1))))
        return self.critic_hl(v_h).float(), self.critic_win(v_h).squeeze(-1).float()

    def _oracle_hl_only(self, ctx: torch.Tensor, priv_vec: torch.Tensor) -> torch.Tensor:
        pv = priv_vec.to(ctx.dtype) if priv_vec.dtype != ctx.dtype else priv_vec
        v_h = F.silu(rms_norm(self.critic_fc1(torch.cat((ctx, pv), dim=1))))
        return self.critic_hl(v_h).float()

    def _hl_expected_scalar(self, v_oracle_logits_f32: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(v_oracle_logits_f32, dim=1)
        return (probs * self.hl_bin_centers.unsqueeze(0)).sum(dim=1)

    def _pwin_logit(self, ctx: torch.Tensor) -> torch.Tensor:
        h = F.silu(rms_norm(self.pwin_fc1(ctx)))
        return self.pwin_fc2(h).squeeze(-1).float()

    def _belief(self, ctx: torch.Tensor) -> torch.Tensor:
        # EXACT match to `model.rs:1631`: NO rms_norm inside belief_fc1!
        h = F.silu(self.belief_fc1(ctx))
        return self.belief_fc2(h).float()

    def forward_policy(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, core_out, ctx_tok, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ctx_tok is not None and hand_bank_oh is not None
        lp = self.policy_from_backbone(ctx, core_out, ctx_tok, hand_bank_oh, action_mask)
        return lp, ctx

    def forward_bootstrap(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, _, _, _ = self.encode_backbone(actor_obs, token_ids, char_equip_ids, False)
        v_logits, ow_logit = self._oracle_heads(ctx, critic_priv)
        return self._hl_expected_scalar(v_logits), torch.sigmoid(ow_logit)

    def forward_rollout(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ctx_tok, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ctx_tok is not None and hand_bank_oh is not None
        lp = self.policy_from_backbone(ctx, core_out, ctx_tok, hand_bank_oh, action_mask)
        v_logits = self._oracle_hl_only(ctx, critic_priv)
        v_oracle = self._hl_expected_scalar(v_logits)
        p_win_prob = torch.sigmoid(self._pwin_logit(ctx))
        return lp, v_oracle, p_win_prob

    def forward_search(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, core_out, ctx_tok, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ctx_tok is not None and hand_bank_oh is not None
        lp = self.policy_from_backbone(ctx, core_out, ctx_tok, hand_bank_oh, action_mask)
        value = torch.sigmoid(self._pwin_logit(ctx)) * 2.0 - 1.0
        return lp, value

    def forward_search_with_belief(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, core_out, ctx_tok, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ctx_tok is not None and hand_bank_oh is not None
        lp = self.policy_from_backbone(ctx, core_out, ctx_tok, hand_bank_oh, action_mask)
        value = torch.sigmoid(self._pwin_logit(ctx)) * 2.0 - 1.0
        belief = self._belief(ctx)
        return lp, value, belief

    def forward_all(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        char_equip_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> ForwardAllOut:
        ctx, core_out, ctx_tok, hand_bank_oh = self.encode_backbone(
            actor_obs, token_ids, char_equip_ids, True
        )
        assert core_out is not None and ctx_tok is not None and hand_bank_oh is not None
        lp = self.policy_from_backbone(ctx, core_out, ctx_tok, hand_bank_oh, action_mask)
        v_oracle_logits, oracle_win_logit = self._oracle_heads(ctx, critic_priv)
        p_win_logit = self._pwin_logit(ctx)
        belief_pred = self._belief(ctx)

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
    # Strip any `_orig_mod.` prefix added by `torch.compile`
    clean = {
        k.removeprefix("_orig_mod."): v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in state_dict.items()
    }
    st_save_file(clean, str(tmp), metadata=cfg.metadata_dict())
    os.replace(tmp, p)


def verify_attention_backward(cfg: RetaimNetConfig, device: torch.device, amp_dtype: torch.dtype | None) -> None:
    """Startup check ensuring selected SDPA/Flex attention backward matches MATH with finite grads."""
    if device.type != "cuda":
        return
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
