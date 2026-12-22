# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Training-mode and parity invariants for RetaimNet (runs on CPU in CI)."""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
    RetaimNet,
    RetaimNetConfig,
)


def _make_batch(bsz: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(12345)
    actor_obs = torch.randn((bsz, ACTOR_OBS_DIM), generator=g, dtype=torch.float32) * 0.1
    token_ids = torch.randint(1, 50, (bsz, NUM_ENTITY_TOKENS), generator=g, dtype=torch.int64)
    char_equip_ids = torch.randint(1, 50, (bsz, CHAR_EQUIP_SLOTS), generator=g, dtype=torch.int64)
    critic_priv = torch.randn((bsz, PRIVILEGED_DIM), generator=g, dtype=torch.float32) * 0.1
    action_mask = torch.zeros((bsz, ACTION_SPACE_SIZE), dtype=torch.float32)
    action_mask[:, :8] = 1.0
    return actor_obs, token_ids, char_equip_ids, critic_priv, action_mask


def _build_net(id_dropout: float) -> RetaimNet:
    torch.manual_seed(42)
    cfg = RetaimNetConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        ffn_mult=2,
        actor_h3_blocks=0,
        critic_h3_blocks=1,
        id_dropout=id_dropout,
        attn_backend="math",
    )
    return RetaimNet(cfg)


class ModelInvariantsTest(unittest.TestCase):
    def test_id_dropout_preserves_static_sem(self) -> None:
        batch = _make_batch()
        net_off = _build_net(id_dropout=0.0)
        net_on = _build_net(id_dropout=0.5)
        net_on.load_state_dict(net_off.state_dict())

        # With zeroed id_emb, dropping 100% of learned IDs must leave outputs identical
        # because STATIC_SEM is never dropped.
        with torch.no_grad():
            net_off.id_emb.weight.zero_()
            net_on.id_emb.weight.zero_()
        net_off.train()
        net_on.train()
        out_off = net_off.forward_all(*batch)
        with mock.patch("torch.rand", side_effect=lambda shape, **_kw: torch.ones(shape)):
            out_on = net_on.forward_all(*batch)
        for a, b in zip(out_off, out_on, strict=True):
            self.assertLessEqual(float((a - b).abs().max().item()), 1e-6)

        # With non-zero id_emb, forced 100% id_dropout MUST actually drop learned ID vectors.
        net_nz_off = _build_net(id_dropout=0.0)
        net_nz_on = _build_net(id_dropout=0.5)
        net_nz_on.load_state_dict(net_nz_off.state_dict())
        net_nz_off.train()
        net_nz_on.train()
        out_nz_off = net_nz_off.forward_all(*batch)
        with mock.patch("torch.rand", side_effect=lambda shape, **_kw: torch.ones(shape)):
            out_nz_on = net_nz_on.forward_all(*batch)
        diff = float((out_nz_off.log_probs - out_nz_on.log_probs).abs().max().item())
        self.assertGreater(diff, 1e-3)

    def test_id_dropout_noop_in_eval(self) -> None:
        batch = _make_batch()
        net_off = _build_net(id_dropout=0.0)
        net_on = _build_net(id_dropout=0.9)
        net_on.load_state_dict(net_off.state_dict())
        net_off.eval()
        net_on.eval()
        with torch.no_grad():
            out_off = net_off.forward_all(*batch)
            out_on = net_on.forward_all(*batch)
        for a, b in zip(out_off, out_on, strict=True):
            self.assertEqual(float((a - b).abs().max().item()), 0.0)

    def test_forward_all_finite_grads(self) -> None:
        batch = _make_batch()
        net = _build_net(id_dropout=0.15)
        net.train()
        out = net.forward_all(*batch)
        loss = (
            -out.log_probs[:, :8].mean()
            + out.v_oracle_logits.square().mean()
            + out.oracle_win_logit.square().mean()
            + out.p_win_logit.square().mean()
            + out.belief_pred.square().mean()
            + out.aux_eor_hp.square().mean()
            + out.aux_eor_ko.square().mean()
            + out.aux_char_surv.square().mean()
        )
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        for name, param in net.named_parameters():
            if param.grad is not None:
                self.assertTrue(bool(torch.isfinite(param.grad).all().item()), f"non-finite grad for {name}")


if __name__ == "__main__":
    unittest.main()
