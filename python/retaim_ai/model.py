# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Entity-Centric Transformer with Asymmetric Actor-Critic and Auxiliary Belief Head.

Designed for both fast Apple Silicon (M4 MPS) debugging (`d_model=128, n_layers=3`)
and full-scale GCP L4/A100 training (`d_model=256, n_layers=5`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


class RetaimNet(nn.Module):
    def __init__(
        self,
        global_dim: int = 32,
        num_tokens: int = 32,
        token_feat_dim: int = 16,
        privileged_dim: int = 48,
        action_dim: int = 104,
        vocab_size: int = 4500,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.num_tokens = num_tokens
        self.token_feat_dim = token_feat_dim
        self.action_dim = action_dim

        self.id_emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(token_feat_dim + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.slot_pos_emb = nn.Parameter(torch.randn(1, num_tokens + 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        # Policy (Actor) head: strictly partial-information
        self.actor_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim),
        )

        # Asymmetric Value (Critic) head: sees privileged opponent info during training
        self.critic_head = nn.Sequential(
            nn.Linear(d_model * 2 + privileged_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # Auxiliary belief head: predicts privileged opponent summary from partial-info representation
        # Forces the Transformer backbone to track opponent dice & key cards (card counting)
        self.belief_head = nn.Linear(d_model * 2, privileged_dim)

    def encode_backbone(self, actor_obs: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode global + 32 entity tokens into a `[B, 2 * d_model]` partial-info representation."""
        bsz = actor_obs.shape[0]
        g_feat = actor_obs[:, : self.global_dim]
        t_feat = actor_obs[:, self.global_dim :].view(bsz, self.num_tokens, self.token_feat_dim)

        g_tok = self.global_proj(g_feat).unsqueeze(1)  # [B, 1, D]
        id_vec = self.id_emb(token_ids.clamp(0, self.id_emb.num_embeddings - 1))  # [B, T, 32]
        e_tok = self.token_proj(torch.cat([t_feat, id_vec], dim=-1))  # [B, T, D]

        seq = torch.cat([g_tok, e_tok], dim=1) + self.slot_pos_emb  # [B, T+1, D]
        out = self.encoder(seq)

        cls_out = out[:, 0]
        mean_ent = out[:, 1:].mean(dim=1)
        return torch.cat([cls_out, mean_ent], dim=-1)  # [B, 2D]

    def forward_actor(
        self, actor_obs: torch.Tensor, token_ids: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        repr_vec = self.encode_backbone(actor_obs, token_ids)
        logits = self.actor_head(repr_vec)
        # Mask illegal actions safely for float32 / bfloat16 / MPS
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        return masked_logits, repr_vec

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        token_ids: torch.Tensor,
        critic_priv: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        masked_logits, repr_vec = self.forward_actor(actor_obs, token_ids, action_mask)
        dist = Categorical(logits=masked_logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        critic_in = torch.cat([repr_vec, critic_priv], dim=-1)
        value = self.critic_head(critic_in).squeeze(-1)
        belief_pred = self.belief_head(repr_vec)
        return action, log_prob, entropy, value, belief_pred


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
